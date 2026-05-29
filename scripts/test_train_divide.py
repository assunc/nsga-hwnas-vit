import os
from shutil import copyfile
import math
import random

ratio = 0.1 #10% test images 90% train divide
source_pictures = r'C:\Users\lotte\Documents\direct_steering\y_center'
train_dir = r'C:\Users\lotte\Documents\steering_flowers\train\y_center'
test_dir = r'C:\Users\lotte\Documents\steering_flowers\test\y_center'

images =  os.listdir(source_pictures)

num_images = len(images)
num_test_images = math.ceil(ratio*num_images)

for i in range(num_test_images):
    idx = random.randint(0, len(images)-1)
    file= images[idx]
    copyfile(os.path.join(source_pictures, file),os.path.join(test_dir, file))
    images.remove(images[idx])

for file in images:
    copyfile(os.path.join(source_pictures, file),os.path.join(train_dir, file))

print("Training and test set have been made")
