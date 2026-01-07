# RegionSense Configuration

# Official LoveDA mapping matches the "Raw" values our model learned:
# 1 = Background
# 2 = Building
# 3 = Road
# 4 = Water
# 5 = Barren
# 6 = Forest
# 7 = Agriculture (Note: This might be clipped/ignored if model only had 7 outputs [0..6]. 
#                  For safety, we map it, but it might not appear if trained with NUM_CLASSES=7)

CLASSES = {
    0: {'name': 'No Data/Unused', 'color': [0, 0, 0]},      # Black
    1: {'name': 'Background',     'color': [255, 255, 255]},# White
    2: {'name': 'Building',       'color': [255, 0, 0]},    # Red
    3: {'name': 'Road',           'color': [255, 255, 0]},  # Yellow
    4: {'name': 'Water',          'color': [0, 0, 255]},    # Blue
    5: {'name': 'Barren',         'color': [159, 129, 183]},# Purple
    6: {'name': 'Forest',         'color': [0, 255, 0]},    # Green
    7: {'name': 'Agriculture',    'color': [255, 0, 255]}   # Magenta
}

# Training Parameters
IMG_SIZE = (512, 512)
# Ensure this matches what was used in training, or update for future
NUM_CLASSES = 8 # Safety: 0..7 requires 8 slots. 
