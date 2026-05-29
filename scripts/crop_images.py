import skimage
import skimage.io as sk
from matplotlib import pyplot as plt
import xml.etree.ElementTree as ET
import os

#xml_path = r'C:\Users\lotte\Documents\TF\workspace\flowers\images\test\00004500.xml'
xml_path = r'C:\Users\lotte\Documents\TF\workspace\flowers\images\test'
images_destination_path = r'C:\Users\lotte\Documents\cropped_flowers\test'
jpg_extension = '.jpg'
all_xml_files =  os.listdir(xml_path)[1::2]
print(all_xml_files)

for f in all_xml_files:
    xml_file_path = os.path.join(xml_path,f)
    print(xml_file_path)
    tree = ET.parse(xml_file_path)
    root = tree.getroot()
    object_counter = 0
    image_name=xml_file_path.split("\\")[-1]
    print(image_name)
    #xml_path = r'C:\Users\lotte\Documents\TF\workspace\flowers\images\test'
    original_image_path = os.path.join(xml_path,image_name[:-4]+jpg_extension)
    print(original_image_path)
    original_image = sk.imread(original_image_path)
    for member in root.findall('object'):
        cls = member[0].text
        x_min = int(member[4][0].text)
        x_max = int(member[4][2].text)
        y_min = int(member[4][1].text)
        y_max = int(member[4][3].text)
        print(cls,x_min,x_max,y_min,y_max)
        img_crop = original_image[y_min:y_max,x_min:x_max]
        #sk.imshow(img_crop)
        #sk.show()
        new_name = image_name[:-4]+'_'+str(object_counter)+jpg_extension
        new_filepath = os.path.join(images_destination_path,cls,new_name)
        print(new_filepath)
        sk.imsave(new_filepath,img_crop)
        object_counter += 1

#fname = 'zonnebloem_test.jpg'
#img = sk.imread(fname)
#img_crop = img[200:600,150:450]
#sk.imshow(img_crop)
#sk.show() #disable to avoid waiting
#crop_fname = 'zonnebloem_crop.jpg'
#sk.imsave(crop_fname,img_crop)
