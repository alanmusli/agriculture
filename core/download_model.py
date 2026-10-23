from modelscope import snapshot_download

print("Downloading model ... ")

model_dir = snapshot_download(
    "NAULLM/Sinong1.0-8B",
    local_dir='models/Sinong1.0-8B',
)

print("Model downloaded ... ")