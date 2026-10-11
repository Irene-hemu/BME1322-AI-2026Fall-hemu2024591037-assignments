import importlib.util
from pathlib import Path
_s=importlib.util.spec_from_file_location("frozen_final",Path(__file__).with_name("final_ai.py"))
_m=importlib.util.module_from_spec(_s)
_s.loader.exec_module(_m)
class GomokuAI(_m.GomokuAI):
    def __init__(self,*args):
        super().__init__(*args)
        self.use_opponent_vct_defense = False
