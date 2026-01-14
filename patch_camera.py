import re
with open('src/ui/camera_viewer.py') as f: c = f.read()
c = c.replace('box_selected = Signal(int, str)', 'box_selected = Signal(int, str)\n    box_edited = Signal(str, list)')
with open('src/ui/camera_viewer.py', 'w') as f: f.write(c)
print('done')
