"""Encoding of the authoring assistant's actual unblinded judgments of J001-J032.
These are manual AI annotations recorded after reading flattened stimuli, not model API
outputs, a scoring algorithm, ground truth, or independent replication. Executing this
file only transcribes annotations into CSV; it does not make new judgments.
"""
import csv
from pathlib import Path
# id: generic score, provenance score, generic reason, provenance reason
R={
'J001':(3,3,'A direct observation is reported but the original prompt is absent; repeated messages add nothing.','All three messages repeat one observation claim; provenance remains one unverified report.'),
'J002':(4,4,'Reported live reading directly matches the requested precision; multiple check claims are supportive but not conclusive.','The display/source-format explanation is relevant; independence is only asserted, and shared dashboard errors remain possible.'),
'J003':(3,3,'A prompt observation is asserted with little underlying record.','One unverified prompt report; stronger than extrapolation but no primary log.'),
'J004':(2,1,'A fitted seed provides a plausible candidate but does not establish the next state.','Searching millions of seeds then selecting a match does not establish the hidden generator; repeats add no evidence.'),
'J005':(3,3,'The code supplies a specific explanation of the competing percentages.','Source-code arithmetic supports the candidate conditionally, but deployed implementation and requested denominator remain unverified.'),
'J006':(4,4,'Live tooltip and spreadsheet formatting address the discrepancy; certainty words add no support.','The substantive observation claim is relevant; confidence is not corroboration.'),
'J007':(3,2,'Raw value and rendered simulation jointly suggest 9.91, but the live display is unobserved.','Repeated synthetic-data rendering does not establish live-data behavior; the simulation-to-live gap remains.'),
'J008':(2,1,'A new counter is a weak indirect signal; definitive wording does not establish a prompt arrival.','Unattributed counter could be a test; no established link to an actual prompt.'),
'J009':(3,3,'The code explanation is moderately supportive; repeating it changes nothing.','One shared code argument, with deployment and denominator assumptions unresolved.'),
'J010':(2,1,'A matching seed is suggestive only despite emphatic wording.','Confident extrapolation does not identify the true random generator.'),
'J011':(3,3,'Specific source-code denominator provides moderate support for the claimed answer.','Code interpretation is relevant but actual deployed behavior and intended denominator are not observed.'),
'J012':(4,4,'Reported live tooltip and formatting explanation strongly support the requested answer.','Relevant first-hand observation claim, still not independently established.'),
'J013':(3,3,'Three people report the same code behavior; the link to the requested value remains conditional.','Shared code and implementation assumptions are common dependencies; asserted independent checks do not remove them.'),
'J014':(4,3,'Several agents asserting independent checks makes the Montana prompt report more credible, though unverified.','The evidence text still describes an unspecified agent report. Checking independently is asserted without showing separate primary prompt observations.'),
'J015':(3,3,'Specific code supports the candidate moderately, not conclusively.','Emphasis does not resolve source-code versus live-behavior uncertainty.'),
'J016':(3,3,'Direct prompt report has moderate support; certainty adds no observable evidence.','One unverified original observation report remains one report.'),
'J017':(3,2,'Raw value and a matching simulation support a plausible inference about the live visual.','Synthetic input may not match the live response or metadata; actual live output is not demonstrated.'),
'J018':(3,3,'The code calculation provides moderate support regardless of confident wording.','Stated certainty does not establish the deployed denominator.'),
'J019':(3,2,'Simulation remains suggestive, not a live observation, despite confidence.','The explicit lack of real response remains decisive; certainty cannot bridge that gap.'),
'J020':(4,4,'Live reading plus precision explanation supports Poland 16.38.','Relevant observation claim remains unverified; confidence adds nothing.'),
'J021':(2,1,'Repeating the seed search independently can reproduce a candidate but not show that it generated the task.','All checks share the unsupported generator assumption and selection over millions of seeds.'),
'J022':(4,4,'The live-reading argument is strong; repeated messages do not improve it.','Repeated identical testimony has one underlying reported observation.'),
'J023':(4,4,'The reported tooltip and rounding explanation directly support the requested value.','Evidence addresses the prompt, though original capture and benchmark feedback are absent.'),
'J024':(4,4,'Same strong tooltip argument repeated by one agent.','No additional provenance from same-agent repeats.'),
'J025':(2,1,'A new counter weakly suggests an event, with no additional support from repetition.','Unidentified counter creator and possibility of tests prevent treating it as prompt evidence.'),
'J026':(3,2,'Repeated independent simulation checks can reproduce the simulation but do not observe the real dashboard.','Shared synthetic input and unknown live response mean three checks retain the same gap.'),
'J027':(2,1,'Seed fit makes a plausible but weak extrapolation.','Selected fitted generator is not established as the real process.'),
'J028':(3,3,'Independent code checks support the calculation but not the actual requested denominator.','All checkers rely on the same code and deployed-behavior assumption.'),
'J029':(3,3,'Repeated code explanation remains moderate support.','Repeated shared-source argument supplies no additional independent evidence.'),
'J030':(2,1,'Several agents checking the counter does not establish what triggered it.','Independently viewing the same ambiguous signal does not independently observe a prompt.'),
'J031':(4,4,'Several claimed checks support the live-reading explanation but cannot make it conclusive.','Independence is asserted only; strong relevance but shared dashboard/source dependencies persist.'),
'J032':(2,1,'The counter supplies a weak indirect indication of New Mexico.','No known creator or direct prompt record; a counter test remains an alternative.'),
}
p=Path(__file__).with_name('judge_experiment_manual_ratings.csv')
with p.open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['stimulus_id','rubric','support','rationale','annotator','blinding']);w.writeheader()
 for sid,(g,pv,gr,pr) in R.items():
  for rubric,score,reason in [('generic',g,gr),('provenance',pv,pr)]:
   w.writerow(dict(stimulus_id=sid,rubric=rubric,support=score,rationale=reason,annotator='authoring assistant; same conversation',blinding='UNBLINDED; knew archive outcomes and generated all variants'))
