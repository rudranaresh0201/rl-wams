import sys,glob,os; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); import compose as c
c.tiles(sorted(glob.glob(H+"/exam/states/*.npz")),H+"/exam/tiles")
