import tempfile
import unittest
from pathlib import Path
from bcmodel.data import assign_groups,normalize,read_samples
from bcmodel.model import BackchannelClassifier
from bcmodel.model_v2 import BackchannelClassifierV2


class ModelTests(unittest.TestCase):
    def test_related_samples_are_one_connected_group(self):
        rows=[{'normalized_text':'a','group_id':'one','utterance_id':'u1'},
              {'normalized_text':'b','group_id':'one','utterance_id':'u2'},
              {'normalized_text':'b','group_id':'two','utterance_id':'u3'},
              {'normalized_text':'c','group_id':'three','utterance_id':'u4'}]
        groups=assign_groups(rows)
        self.assertEqual(len(set(groups[:3])),1)
        self.assertNotEqual(groups[0],groups[3])

    def test_normalization_keeps_negation(self):
        self.assertEqual(normalize(' 嗯，对，但是别说了！ '),'嗯对但是别说了')

    def test_save_reload_and_unknown_rejection(self):
        model=BackchannelClassifier().fit(['嗯嗯','对对','继续讲','停一下','不要说','等等'],[1,1,1,0,0,0])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.joblib';model.save(path)
            loaded=BackchannelClassifier.load(path)
            self.assertEqual(model.predict(['嗯嗯','不要说']).tolist(),loaded.predict(['嗯嗯','不要说']).tolist())
            self.assertEqual(loaded.predict(['','！？','🦕🦖']).tolist(),[0,0,0])

    def test_workbook_does_not_use_annotation_as_input(self):
        rows,_=read_samples(Path(__file__).resolve().parents[1]/'data.xlsx')
        self.assertTrue(all(r['normalized_text']==normalize(r['text']) for r in rows))

    def test_v2_common_loader_and_unknown_rejection(self):
        model=BackchannelClassifierV2().fit(['嗯嗯','对对','继续讲','停一下','不要说','等等'],[1,1,1,0,0,0])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'v2.joblib';model.save(path)
            loaded=BackchannelClassifier.load(path)
            self.assertEqual(model.predict(['对对','别说']).tolist(),loaded.predict(['对对','别说']).tolist())
            self.assertEqual(loaded.predict(['','！？','🦕🦖']).tolist(),[0,0,0])


if __name__=='__main__':unittest.main()

