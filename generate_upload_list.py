import os, json
root = r'C:\Users\Soma\Downloads\NeuroSpeakAI_Professional_App_Repository'
out = os.path.join(root, 'upload_files_for_github.json')
files = []
for dirpath, dirnames, filenames in os.walk(root):
    if '__pycache__' in dirpath:
        continue
    for f in filenames:
        if f.endswith('.pyc'):
            continue
        files.append(os.path.join(dirpath, f))
with open(out, 'w', encoding='utf-8') as fh:
    json.dump(files, fh)
print(out)
