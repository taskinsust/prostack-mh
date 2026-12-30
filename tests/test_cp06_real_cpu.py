"""Synthetic-only unit tests for the new pinned CPU validation runner."""
import unittest
from unittest.mock import patch
import hashlib

from prostack_mh.cp06_real_cpu import (PrivateRow, _lexical_quarantine,
    _verify_payload, _balanced_indices, run_validation_only)
from prostack_mh.config import ContractError


class RealCpuContracts(unittest.TestCase):
    def test_payload_pin_fail_closed(self):
        payload=b"independent fake bytes"
        pin=("dummy",len(payload),hashlib.sha256(payload).hexdigest(),1)
        _verify_payload(payload,pin)
        with self.assertRaises(ContractError):
            _verify_payload(payload+b"x",pin)

    def test_acknowledgement_rejects_before_reading(self):
        with patch("prostack_mh.cp06_real_cpu._prepared") as prepared:
            with self.assertRaises(ContractError):
                run_validation_only("unused",local_research_acknowledgement=False)
            prepared.assert_not_called()

    def test_duplicate_mixed_connected_and_same_label_val_precedence(self):
        a="red copper lantern resting on a narrow cedar shelf beside blue ceramic bowl"
        b="blue spiral compass stored under a green velvet cloth next to a silver key"
        rows=[
            PrivateRow("a","a",a,0,"train"),PrivateRow("b","b",a,1,"train"),
            PrivateRow("c","c",b,0,"train"),PrivateRow("d","d",b,0,"val"),
            PrivateRow("e","e","independent fictional pearl mirror in an orange parcel with ribbon",1,"train")
        ]
        kept,audit=_lexical_quarantine(rows)
        self.assertEqual({r.key for r in kept},{"d","e"})
        self.assertEqual(audit["mixed_groups"],1)
        self.assertEqual(audit["connected_groups"],2)
        self.assertEqual(audit["rows_removed"],3)
        self.assertEqual(audit["cross_split_shingle_pairs"],1)

    def test_balancing_and_determinism(self):
        y=[0,0,1,1,1]
        a=_balanced_indices(y,42)
        self.assertEqual(a,_balanced_indices(y,42))
        self.assertEqual(len(a),6)
        self.assertEqual(sum(y[i]==0 for i in a),3)
        self.assertEqual(sum(y[i]==1 for i in a),3)
        with self.assertRaises(ContractError):
            _balanced_indices(y,9)


if __name__=="__main__":
    unittest.main()
