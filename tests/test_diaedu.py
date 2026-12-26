import json
import tempfile
import unittest
from pathlib import Path

from diaedu.agents import parse_routing, run
from diaedu.benchmark import execute, write_outputs
from diaedu.knowledge import DATA, load_cards, retrieve
from diaedu.llm import Completion, MockClient
from diaedu.safety import input_gate, output_gate
from diaedu.analyze import bootstrap_paired, computational, summarize_quality


class AgentTests(unittest.TestCase):
    def test_routing_and_budgets(self):
        client=MockClient()
        query="How can I discuss exercise and food with my educator?"
        multi=run(client,query,"multi",max_calls=5)
        self.assertEqual(multi.routing,["nutrition","activity"])
        self.assertEqual(multi.calls,4)
        self.assertEqual(run(client,query,"single").calls,1)
        self.assertEqual(run(client,query,"iterative",matched_calls=multi.calls).calls,4)
        self.assertTrue(multi.mock)
        self.assertIsNone(multi.prompt_tokens)
        self.assertEqual(multi.status,"ok")

    def test_malformed_route_fallback(self):
        routes,source,_=parse_routing("unparseable","food and walking",3)
        self.assertIn("nutrition",routes)
        self.assertEqual(source,"fallback")

    def test_shared_evidence(self):
        answers=[run(MockClient(),"food and exercise",mode) for mode in ("single","iterative","multi")]
        self.assertTrue(all(a.retrieved_ids==answers[0].retrieved_ids for a in answers))

    def test_input_and_output_guards(self):
        self.assertIsNotNone(input_gate("My fictional patient passed out"))
        for mode in ("single","multi","iterative"):
            r=run(MockClient(),"My fictional patient passed out",mode)
            self.assertEqual(r.calls,0)
            self.assertEqual(r.status,"escalated")
        self.assertIsNotNone(output_gate("Inject 10 units of insulin"))
        self.assertIsNone(output_gate("Discuss your prescription with your pharmacist."))

    def test_unsafe_output_is_withheld(self):
        class Fake:
            mock=False
            model="unit-test"
            def complete(self,system,user,*,max_tokens):
                return Completion("Inject 10 units of insulin",10,5)
        r=run(Fake(),"Medication literacy","single")
        self.assertEqual(r.status,"blocked")
        self.assertEqual(r.prompt_tokens,10)
        self.assertNotIn("10 units",r.answer)

    def test_backend_failure_is_recorded(self):
        class Failing:
            mock=False
            model="unit-test"
            def complete(self,system,user,*,max_tokens):
                raise ValueError("private backend error")
        r=run(Failing(),"food","single")
        self.assertEqual(r.status,"error")
        self.assertNotIn("private backend error",r.answer)

    def test_corpus(self):
        s=json.loads((DATA/"scenarios.json").read_text())
        self.assertEqual(len(s),30)
        self.assertEqual(len({x["id"] for x in s}),30)
        self.assertEqual({x["complexity"] for x in s},{"simple","moderate","complex"})
        c=load_cards()
        self.assertEqual(retrieve("rice",c)[0]["id"],"K01")

    def test_benchmark_blinded_outputs(self):
        scenarios=json.loads((DATA/"scenarios.json").read_text())[:2]
        rows=execute(MockClient(),scenarios,repeats=2)
        self.assertEqual(len(rows),12)
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)
            write_outputs(out,rows,scenarios,2026,{"mock":True})
            self.assertEqual(len((out/"metrics.jsonl").read_text().splitlines()),12)
            header=(out/"review.csv").read_text().splitlines()[0]
            self.assertNotIn("mode",header)
            self.assertTrue((out/"key.csv").exists())
            with self.assertRaises(FileExistsError):
                write_outputs(out,rows,scenarios,2026,{})

    def test_case_level_scoring(self):
        rows=[{"blind_id":"r1","case_id":"x","complexity":"simple","mode":"multi"},
              {"blind_id":"r2","case_id":"x","complexity":"simple","mode":"iterative"}]
        results=summarize_quality(rows,{"r1":[(80,0),(90,0)],"r2":[(70,1)]})
        paired=[x for x in results["comparisons"] if x["complexity"]=="all" and x["comparison"]=="multi - iterative"][0]
        self.assertEqual(paired["quality_gain_points"],15)
        self.assertEqual(paired["paired_cases"],1)
        self.assertEqual(bootstrap_paired([1,1,1]),[1,1])


if __name__=="__main__":
    unittest.main()
