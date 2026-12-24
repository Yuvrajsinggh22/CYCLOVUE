from dataclasses import replace
import json

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

from src.config import load_config
from src.data.channels import INPUT_MODES, normalize_with_mask, stats_for_channels, normalize_frame
from src.data.ibtracs_alignment import read_ibtracs, align_observations, normalize_longitude, distance_km, tcir_atcf_id
from src.data.normalization_v2 import train_sample, compute_four_channel_stats, file_hash
from src.data.tcir_dataset import TCIRDataset
from src.data.training_imbalance import candidate_weights


def test_ibtracs_units_and_missing_values(tmp_path):
    p=tmp_path/'ib.csv'
    p.write_text('SID,ISO_TIME,LAT,LON,BASIN,USA_ATCF_ID,TRACK_TYPE,USA_WIND,USA_PRES,NEWDELHI_WIND,WMO_AGENCY\n'
                 ',,degrees_north,degrees_east,,,,kts,mb,kts,\n'
                 'S1,2017-01-01 00:00:00,10,240,NA,AL012017,main,0,1000, ,newdelhi\n'
                 'S1,2017-01-01 03:00:00,10,240,NA,AL012017,spur,40,990,30,\n'
                 'S2,invalid,10,20,NI,IO022017,main,40,990,30,\n')
    d,summary=read_ibtracs(p)
    assert summary['units_row_removed'] and summary['non_main_records_excluded']==1 and summary['invalid_key_or_position_records']==1
    assert d.iloc[0].BASIN=='NA' and d.iloc[0].longitude_normalized==-120
    assert d.iloc[0].USA_WIND==0 and pd.isna(d.iloc[0].NEWDELHI_WIND)
    assert str(d.timestamp_utc.dtype)=='datetime64[ns, UTC]'
    assert d.iloc[0].csv_record==1


def _tcir():
    return pd.DataFrame(dict(ID=['201701I']*4+['201702I'], source_file=['all_2017']*5,source_row_idx=range(5),
        time_parsed=['2017-01-01 00:00:00','2017-01-01 03:00:00','2017-01-01 08:00:00','2017-01-01 15:00:00','2017-01-01 00:00:00'],
        data_set=['IO']*5,lat=[10.]*5,lon=[70.]*5,split=['train']*4+['test'],Vmax=[40]*5))


def _ib():
    return pd.DataFrame(dict(SID=['S1']*4,USA_ATCF_ID=['IO012017']*4,BASIN=['NI']*4,TRACK_TYPE=['main']*4,
        timestamp_utc=pd.to_datetime(['2017-01-01 00:00:00','2017-01-01 03:00:00','2017-01-01 09:00:00','2017-01-01 15:00:00'],utc=True),
        LAT=[10.,10.,10.,30.],LON=[70.]*4,longitude_normalized=[70.]*4,USA_WIND=[36.,40.,45.,60.]))


def test_alignment_exact_approximate_and_unmatched():
    result,crosswalk=align_observations(_tcir(),_ib())
    assert len(result)==5 and crosswalk.identity_status.tolist()==['verified','unmatched']
    assert result.match_status.tolist()==['matched','matched','matched','unmatched','unmatched']
    assert result.match_quality.iloc[:3].tolist()==['exact','exact','approximate']
    assert result.ib_time_delta_hours.iloc[2]==1
    assert result.match_reason.iloc[3]=='exact_timestamp_outside_distance'
    assert pd.isna(result.ib_usa_wind.iloc[4]) and result.split.tolist()==_tcir().split.tolist()


def test_ambiguous_identity_and_exact_observation_rejected():
    ib=_ib(); dupe=ib.iloc[:1].assign(SID='S2')
    r,c=align_observations(_tcir(),pd.concat([ib,dupe],ignore_index=True))
    assert (r.iloc[:4].match_status=='ambiguous').all() and c.iloc[0].identity_status=='ambiguous'
    # A duplicate at the approximate target's exact time cannot be resolved by wind values.
    t=_tcir();t.loc[2,'time_parsed']='2017-01-01 09:00:00'
    dd=ib.iloc[[2]].assign(USA_WIND=90)
    r,_=align_observations(t,pd.concat([ib,dd],ignore_index=True))
    assert r.iloc[2].match_status=='ambiguous'


def test_identity_and_longitude():
    assert tcir_atcf_id('201701I')=='IO012017'
    assert tcir_atcf_id('201715W')=='WP152017'
    assert tcir_atcf_id('invalid') is None
    data=_ib();data["USA_ATCF_ID"]="IO012017:WP992017"
    _,crosswalk=align_observations(_tcir(),data)
    assert crosswalk.iloc[0].identity_status=="verified"
    assert normalize_longitude(243.8)==pytest.approx(-116.2)
    assert distance_km(0.,179.9,0.,-179.9)==pytest.approx(22.239,abs=.01)


def test_no_storm_leakage():
    t=_tcir();t.loc[1,'split']='test'
    with pytest.raises(ValueError,match='Storm-disjoint'): align_observations(t,_ib())
    t['storm_first_year']=2017
    with pytest.raises(ValueError,match='storm-disjoint'): train_sample(t)


def test_mask_observed_zero_and_pmw_sentinel():
    frame=np.array([[[250,230,0.,0.],[250,np.inf,np.nan,1e20],[250,230,0.,-1e20]]],np.float32)
    stats={'mean':[250,230,0,0],'std':[1,1,1,1],'selected_channels':[0,1,2,3],'fit_split':'train'}
    mean,std=stats_for_channels(stats,[0,1,2,3]);image,mask,fraction,available=normalize_with_mask(frame,[0,1,2,3],mean,std)
    assert image[2,0,0]==0 and mask[2,0,0]==1 and image[2,0,1]==0 and mask[2,0,1]==0
    assert mask[3,0].tolist()==[1,0,0] and fraction[3]==pytest.approx(1/3) and available[3]
    assert np.isfinite(image).all() and (image[mask==0]==0).all()


@pytest.mark.parametrize('mode,n',[('ir1_wv_vis',3),('ir1_wv_pmw',3),('ir1_wv_vis_pmw',4)])
def test_dataset_modes_and_data_quality(tmp_path,mode,n):
    path=tmp_path/'sample.h5'
    with h5py.File(path,'w') as h:
        data=np.zeros((1,201,201,4),np.float32);data[...,0]=250;data[...,1]=230;data[0,0,0,3]=1e20;h['matrix']=data
    cfg=replace(load_config(),data_mode='local',local_root=tmp_path,tcir_files={'a':path.name})
    index=pd.DataFrame({'source_file':['a'],'source_row_idx':[0],'ID':['x'],'split':['train'],'Vmax':[40], 'ib_usa_wind':[9999]})
    stats={'mean':[250,230,0,0],'std':[1,1,1,1],'selected_channels':[0,1,2,3],'fit_split':'train'}
    ds=TCIRDataset('train',index,stats,cfg,input_mode=mode,return_quality=True)
    image,target,mask,quality=ds[0]; ds.close()
    assert image.shape==mask.shape==(n,201,201) and mask.dtype==torch.uint8 and target==40
    assert quality['available'].all() and torch.isfinite(image).all()
    if 3 in INPUT_MODES[mode]: assert mask[-1,0,0]==0


def test_training_only_statistics_and_no_overwrite(tmp_path):
    h5=tmp_path/'synthetic.h5'
    with h5py.File(h5,'w') as h:
        a=np.array([[[[2,4,0,1],[4,6,np.nan,1e20]]],[[[1000,1000,1000,1000],[1000,1000,1000,1000]]]],np.float32);h['matrix']=a
    idx=tmp_path/'index.csv';pd.DataFrame({'source_file':['a','a'],'source_row_idx':[0,1],'ID':['a','b'],'storm_first_year':[2014,2017], 'split':['train','test']}).to_csv(idx,index=False)
    cfg=replace(load_config(),data_mode='local',local_root=tmp_path,tcir_files={'a':h5.name})
    out=tmp_path/'stats.json';stats=compute_four_channel_stats(idx,out,sample_size=100,seed=42,block_size=2,cfg=cfg)
    assert stats['sample_size_used']==1 and stats['fit_split']=='train' and stats['dataset_index_sha256']==file_hash(idx)
    assert stats['mean']==[3,5,0,1] and stats['valid_pixels']==[2,2,1,1] and stats['missing_pixels']==[0,0,1,1]
    with pytest.raises(FileExistsError):compute_four_channel_stats(idx,out,cfg=cfg)


def test_historical_legacy_shape_and_stats_projection():
    stats={'mean':[250,230,.5], 'std':[10,10,.2],'selected_channels':[0,1,2]}
    frame=np.ones((2,2,4),np.float32);frame[...,0]=250;frame[...,1]=230;frame[0,0,2]=np.nan
    mean,std=stats_for_channels(stats,[0,1,2]);expected=normalize_frame(frame,[0,1,2],mean,std)
    image,mask,_,_=normalize_with_mask(frame,[0,1,2],mean,std)
    np.testing.assert_array_equal(image,expected);assert mask[2,0,0]==0
    with pytest.raises(ValueError):stats_for_channels(stats,[0,1,3])


def test_weights_normalized():
    counts=np.array([2,0,8]);weights=candidate_weights(counts,1)
    assert weights[1]==0 and np.dot(counts,weights)/counts.sum()==pytest.approx(1)
