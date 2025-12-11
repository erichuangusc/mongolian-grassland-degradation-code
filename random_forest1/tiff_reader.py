import rasterio as rio
import numpy as np

# convert tif to numpy img
def tifToNp(path):
    file_path  = path
    img = rio.open(file_path)
    img = img.read(out_dtype=np.float32)
    return img