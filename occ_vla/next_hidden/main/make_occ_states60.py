"""PREREG (60) draft: confirmation states for libero_10_occluded = main/make_occ_dev_states.py unchanged, only with
more tries per task (that script stops at 50 tries; (60) keeps 50 states per task). RUN ON dlsta ONLY.
Usage (dlsta): python main/make_occ_states60.py --base 70000 --keep 50 --out main/occ_states/conf60"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_occ_dev_states as M

M.MAX_TRIES = 200
if __name__ == "__main__":
    M.main()
