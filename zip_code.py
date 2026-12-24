import os
import zipfile
from pathlib import Path

def create_zip():
    zip_path = "cyclovue_code.zip"
    
    # Folders/files to include
    include_paths = [
        "src",
        "notebooks",
        "tests",
        "config.yaml",
        "requirements.txt",
        "README.md",
        ".gitignore",
        "data/metadata" # We explicitly want this exact path in the zip
    ]
    
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for path_str in include_paths:
            p = Path(path_str)
            if not p.exists():
                continue
            
            if p.is_file():
                zf.write(p, arcname=str(p).replace("\\", "/"))
            elif p.is_dir():
                for root, dirs, files in os.walk(p):
                    # Skip __pycache__
                    if "__pycache__" in dirs:
                        dirs.remove("__pycache__")
                    for file in files:
                        file_path = Path(root) / file
                        arcname = str(file_path).replace("\\", "/")
                        zf.write(file_path, arcname=arcname)
                        
    print(f"Zip created successfully at {zip_path}")

if __name__ == "__main__":
    create_zip()
