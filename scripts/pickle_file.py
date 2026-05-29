import sys
import pickle

sys.path.insert(0,r'C:\Users\lotte\Documents\zigzag')
def read_pickle(fname):

    with open(fname, 'rb') as fp:
        breakdown_cmes = pickle.load(fp)
    print(breakdown_cmes)

if __name__ == '__main__':
    read_pickle(r'C:\Users\lotte\Documents\nsga-net\zigzag\list_of_cmes.pickle')
