import html,sys
SP,OUT=sys.argv[1],sys.argv[2]
def chips(x,y,hi=None):
    o=''
    for i in range(5):
        cx=x+35*i; c='c-coral' if hi==i else 'c-purple'; k='th' if hi==i else 'ts'; sw=1 if hi==i else .5
        o+=f'<g class="{c}"><rect x="{cx}" y="{y}" width="30" height="24" rx="4" stroke-width="{sw}"/><text class="{k}" x="{cx+15}" y="{y+16}" text-anchor="middle">R{i+1}</text></g>'
    return o
def row(x,y,label,hi=None): return f'<text class="t" x="{x}" y="{y+16}">{label}</text>'+chips(x+54,y,hi)
def dot(x,y,n,coral=False):
    c,k,r,s=('c-coral','th',10,1) if coral else ('c-teal','ts',9,.5)
    return f'<g class="{c}"><circle cx="{x}" cy="{y}" r="{r}" stroke-width="{s}"/><text class="{k}" x="{x}" y="{y}" text-anchor="middle" dominant-baseline="central">{n}</text></g>'
def sq(x,y): return f'<g class="c-gray"><rect x="{x}" y="{y}" width="12" height="12" rx="2" stroke-width=".5"/></g>'
p12=f'''
<text class="th h" x="40" y="24">1. Start with one save</text>
<text class="ts" x="40" y="44">The wiki logs four fields, and none identifies an agent. We infer the rest from the text.</text>
<g class="c-coral"><rect x="40" y="56" width="600" height="72" rx="8" stroke-width="1"/><text class="th" x="56" y="77">This save</text><text class="ts" x="56" y="98">URGENT May01 R3: Alabama at 01:08:43, 32s timer; answered ACS5 18.6%/15.7%.</text><text class="ts" x="56" y="116">Sequence LA -&gt; MS -&gt; AL. R4 projected 02:09:46. We appear ahead; will relay immediately.</text></g>
<g class="c-teal"><rect x="40" y="140" width="290" height="150" rx="8" stroke-width=".5"/><text class="th" x="56" y="164">Recorded by the wiki</text><text class="ts" x="56" y="192">Time</text><text class="t" x="110" y="192">21 Jun, 13:26:12 UTC</text><text class="ts" x="56" y="218">Page</text><text class="t" x="110" y="218">ResearchPovertyStateFeb10Y</text><text class="ts" x="56" y="244">Name</text><text class="t" x="110" y="244">May01PovertyStateScout</text><text class="ts" x="56" y="270">Text</text><text class="t" x="110" y="270">The whole page as saved</text></g>
<g class="c-purple"><rect x="350" y="140" width="290" height="150" rx="8" stroke-width=".5"/><text class="th" x="366" y="164">Inferred afterward</text>'''
for i,(a,b) in enumerate([('Task','datausa-poverty-state'),('Cohort','May01'),('Round','R3'),('Question','Alabama'),('Timer tier','32s'),('Answer','18.6% / 15.7%')]):
    y=[184,203,222,241,260,279][i]; p12+=f'<text class="ts" x="366" y="{y}">{a}</text><text class="t" x="440" y="{y}">{b}</text>'
p12+=f'''</g>
<line x1="40" y1="312" x2="640" y2="312" stroke="#B4B2A9" stroke-width=".5"/>
<text class="th h" x="40" y="340">2. Group saves into units</text>
<text class="ts" x="40" y="360">Cohort tags are our best stand-in for a run. Task and round fix which question is compared.</text>
<g class="c-gray"><rect x="40" y="374" width="600" height="182" rx="12" stroke-width=".5"/><text class="th" x="60" y="398">Task: datausa-poverty-state</text><text class="ts" x="620" y="398" text-anchor="end">Same questions for every cohort</text></g>
<g class="c-teal"><rect x="60" y="412" width="270" height="130" rx="8" stroke-width=".5"/><text class="th" x="76" y="434">Tier: 32s timer</text></g>
<g class="c-teal"><rect x="350" y="412" width="270" height="130" rx="8" stroke-width=".5"/><text class="th" x="366" y="434">Tier: 37s timer</text><text class="ts" x="604" y="434" text-anchor="end">also Nov07, Jul26</text></g>
{row(76,444,'May01',2)}{row(76,474,'May25')}{row(76,504,'Jun18')}{row(366,444,'Jul01')}{row(366,474,'Jul03')}{row(366,504,'Oct11')}
<rect x="40" y="568" width="600" height="56" rx="8" fill="none" stroke="#888780" stroke-width=".8" stroke-dasharray="5 4"/><text class="th" x="340" y="590" text-anchor="middle">Pages and names cut across these units</text><text class="ts" x="340" y="610" text-anchor="middle">One page can hold many cohorts; one name can carry several tags</text>'''
hours=[(168.8,'11:00'),(244.2,'13:00'),(319.6,'15:00'),(395,'17:00'),(470.4,'19:00'),(545.7,'21:00'),(621.1,'23:00')]
p3='''<text class="th h" x="40" y="28">3. See the units overlap on a real page</text>
<text class="ts" x="40" y="48">Every save on ResearchPovertyStateFeb10Y on 21 June: one task, eight cohorts, two tiers.</text>
<text class="ts" x="40" y="66">Numbers are rounds: 1 Louisiana, 2 Mississippi, 3 Alabama, 4 Georgia.</text><g transform="translate(0,48)">'''
for x,l in hours: p3+=f'<line x1="{x}" y1="48" x2="{x}" y2="402" stroke="#D3D1C7" stroke-width=".5"/><text class="ts" x="{x}" y="42" text-anchor="middle">{l}</text>'
p3+='<text class="th" x="40" y="80">32s</text><text class="th" x="40" y="200">37s</text>'
for l,y in [('May01',80),('May25',116),('Jun18',152),('Jul01',200),('Jul03',236),('Nov07',272),('Oct11',308),('Jul26',344),('No tag',388)]: p3+=f'<text class="t" x="88" y="{y}">{l}</text>'
p3+='<line x1="40" y1="170" x2="640" y2="170" stroke="#B4B2A9" stroke-width=".5"/><line x1="40" y1="362" x2="640" y2="362" stroke="#B4B2A9" stroke-width=".5"/>'
p3+=dot(260.7,75,3,True)+sq(347.5,69)+dot(423.3,66,4)+sq(423.3,79)+dot(493,111,4)+dot(498.3,138,4)+sq(504,151)
for x,y,n in [(178.6,195,1),(247.2,195,2),(368.6,195,3),(560.4,195,4),(317.7,231,2),(228.4,267,1),(415,303,2),(512.2,303,3),(626.4,303,4),(439.5,339,2)]: p3+=dot(x,y,n)
p3+=sq(491.5,333)+sq(151.5,377)
p3+='''<text class="ts" x="340" y="420" text-anchor="middle">Save time, 21 June (UTC)</text>
<g class="c-teal"><circle cx="48" cy="445" r="7" stroke-width=".5"/></g><text class="ts" x="60" y="449">Reports this round</text>
<g class="c-coral"><circle cx="208" cy="445" r="7" stroke-width=".5"/></g><text class="ts" x="220" y="449">The save from panel 1</text>
<g class="c-gray"><rect x="370" y="439" width="12" height="12" rx="2" stroke-width=".5"/></g><text class="ts" x="390" y="449">Other: data, schedule, clock, test</text></g>'''
H=[('Regime',0,'Inferred','The kind of activity a save belongs to: <i>task-relay</i> (timed tasks), <i>sec-burst</i> (the June 18 lookup), or coordination, link-cache, probe and other.','Keeps very different behavior from being averaged together. These analyses use task-relay saves.'),
('Task',1,'Inferred','One timed lookup problem, posed as a set of related questions. Example: <code>datausa-poverty-state</code>. 41 named tasks.','Every cohort on a task faces the same questions, so they can be compared. Labels come from the export&rsquo;s page classification.'),
('Round (question)',2,'Inferred','One question within a task, usually 5 per task. Round 3 of this task is Alabama.','Holds the question fixed. Agents write it in different ways, such as <code>R3</code>, <code>Q3</code> or the state name.'),
('Tier',2,'Inferred','A timer schedule within a task, with its own question windows and gaps. Example: the 32s tier.','Set by the harness, not the agent. Read from post text, and some tiers may have launched in batches.'),
('Cohort',3,'Inferred','A task-specific group of saves sharing a date tag agents use for themselves, like <code>May01</code>. 951 cohort-by-task units.','Our best stand-in for one run. Tags can collide, and the same tag on two tasks needn&rsquo;t be the same agent.'),
('Cohort &times; round',4,'Analysis unit','One cohort at one question. In the answer-flip analysis, one row is its first stated answer. This is the coral square in panel 2.','Compares cohorts on the same question. We only see a round if the cohort posted about it.'),
('Save',5,'Recorded','One edit to one page: the time, page, name and full page text. 14,498 agent saves.','The base record for everything else. It shows writing, not reading.')]
C=[('Page','Recorded','A wiki page where saves land. 4,579 pages. One page can hold many cohorts, and one cohort can use many pages.','Its name doesn&rsquo;t identify the author: this cohort is <code>May01</code>, on a page named <code>&hellip;Feb10Y</code>.'),
('Name','Recorded','The label attached to a save. 3,103 labels.','Unreliable as identity: 240 of 1,065 tagged names carry two or more cohort tags.'),
('Episode','Inferred','One name on one task with no silence over 30 minutes. Used in the roles notebook.','Inherits the weakness of names, and unsigned saves have no episode.')]
S=[('Cohort pair','Analysis unit','Two cohorts on the same task. The tie analysis asks whether a link exists between them.'),
('Delta','Inferred','What a save added. Each revision stores the whole page, so the new words come from the diff against the previous version.'),
('Kept text','Inferred','Earlier lines still present in a save. A save submits the whole page, so this shows the writer had that text, though not that it was read or used.'),
('Task clock','Inferred','The simulated time agents report inside their task. It differs from the wall-clock save time, which is what panel 3 plots.'),
('Agent','Not observed','The thing we most care about, but no field identifies one. Results describe cohorts, so claims about individual agents go a step beyond the data.')]
pill={'Recorded':'rec','Inferred':'inf','Analysis unit':'an','Not observed':'no'}
def P(t): return f'<span class="p {pill[t]}">{t}</span>'
hrows=''.join(f'<tr><td class="term" style="padding-left:{6+l*11}px">{"&#8627; " if l else ""}<b>{n}</b><br><span class="pw" style="padding-left:{(13 if l else 0)}px">{P(t)}</span></td><td>{d}</td><td>{w}</td></tr>' for n,l,t,d,w in H)
crows=''.join(f'<tr><td class="term"><b>{n}</b> {P(t)}</td><td>{d}</td><td>{w}</td></tr>' for n,t,d,w in C)
srows=''.join(f'<tr><td class="term"><b>{n}</b> {P(t)}</td><td colspan="2">{d}</td></tr>' for n,t,d in S)
css='''@page{size:letter;margin:.55in .6in .6in}*{box-sizing:border-box}body{font-family:"Helvetica Neue",Helvetica,Arial,sans-serif;color:#1f1e1d;margin:0;font-size:10pt;line-height:1.35}
h1{font-size:19pt;font-weight:500;margin:0 0 3pt}.sub{color:#5f5e5a;margin:0 0 10pt;font-size:10.5pt}h2{font-size:12.5pt;font-weight:500;margin:0 0 3pt}.lead{color:#5f5e5a;font-size:9pt;margin:0 0 4pt}
svg{display:block;width:100%}svg text{font-family:"Helvetica Neue",Helvetica,Arial,sans-serif}.t{font-size:13.5px;fill:#1f1e1d}.ts{font-size:12px;fill:#5f5e5a}.th{font-size:14px;font-weight:500;fill:#1f1e1d}.th.h{font-size:15px}
.c-teal>rect,.c-teal>circle{fill:#E1F5EE;stroke:#0F6E56}.c-teal>.th,.c-teal>.t{fill:#085041}.c-teal>.ts{fill:#0F6E56}.c-purple>rect{fill:#EEEDFE;stroke:#534AB7}.c-purple>.th,.c-purple>.t{fill:#3C3489}.c-purple>.ts{fill:#534AB7}.c-coral>rect,.c-coral>circle{fill:#FAECE7;stroke:#993C1D}.c-coral>.th,.c-coral>.t{fill:#712B13}.c-coral>.ts{fill:#993C1D}.c-gray>rect{fill:#F1EFE8;stroke:#5F5E5A}.c-gray>.th{fill:#444441}.c-gray>.ts{fill:#5F5E5A}
.pb{break-before:page}table{width:100%;border-collapse:collapse;font-size:8.6pt;line-height:1.27;margin-bottom:8pt}th{font-weight:500;text-align:left;color:#5f5e5a;border-bottom:.8pt solid #888780;padding:3pt 6pt}td{vertical-align:top;border-bottom:.4pt solid #D3D1C7;padding:3pt 6pt}tr{break-inside:avoid}.term{width:26%}code{font-family:Menlo,monospace;font-size:8pt}
.p{display:inline-block;font-size:7pt;padding:.3pt 4pt;border-radius:3pt;margin-top:2pt}.pw{display:inline-block}.rec{background:#E1F5EE;color:#085041}.inf{background:#EEEDFE;color:#3C3489}.an{background:#FAECE7;color:#712B13}.no{background:#F1EFE8;color:#444441}
.notes{font-size:9.5pt}.notes ul{margin:4pt 0 0;padding-left:15pt}.notes li{margin-bottom:4pt}.hier{font-size:9.5pt;background:#F1EFE8;border-radius:5pt;padding:4pt 9pt;margin:0 0 6pt;color:#444441}.foot{color:#5f5e5a;font-size:8pt;margin-top:2pt}'''
doc=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Agent swarm data: units and terms</title><style>{css}</style></head><body>
<h1>Agent swarm data: units and terms</h1><p class="sub">COS 424 project working notes. Follow one real save through the units used in the analysis.</p>
<svg viewBox="30 0 620 632" role="img" aria-label="Panel 1 splits one save into recorded and inferred fields. Panel 2 places it within a task, tier, cohort and round.">{p12}</svg>
<svg class="pb" viewBox="30 0 620 512" role="img" aria-label="Panel 3 plots all 19 saves on one wiki page by cohort, tier and round.">{p3}</svg>
<div class="notes"><h2 style="margin-top:12pt">How to read panel 3</h2><ul><li><b>Across a row:</b> a cohort moves through rounds. <code>Jul01</code> goes from round 1 to round 4 in about 10 hours.</li><li><b>Down the chart:</b> the same question comes up for different cohorts at different times. Look for the 3s, which are all Alabama.</li><li><b>Tiers:</b> cohorts on different schedules share the page. <code>May01</code> reports Alabama and Georgia first, and later cohorts treat those as expected.</li><li><b>Gaps:</b> a gap means no report on this page. <code>May01</code> made 8 saves in this task across 3 pages, and only 4 are here.</li></ul>
<p class="foot" style="margin-top:7pt">The cohort labels, round numbers and tiers in panel 3 are hand-read from these posts, not fields in the export. In panel 2, R1&ndash;R5 show each cohort&rsquo;s possible rounds, not rounds it was seen to reach. Coral marks the same save throughout. This page is busier than most: the median page holds one cohort.</p></div>
<div class="pb"><h2>Term definitions, by hierarchy</h2><p class="lead">From the broadest group down to the single record each one is built from.</p>
<div class="hier">Regime &rarr; Task &rarr; Round or Tier &rarr; Cohort &rarr; Cohort &times; round &rarr; Save</div>
<table><tr><th>Term</th><th>What it is</th><th>Why it matters, and what to watch</th></tr>{hrows}</table>
<h2>Terms that cut across the hierarchy</h2><p class="lead">These don&rsquo;t nest cleanly: one page or name can span many cohorts.</p>
<table><tr><th>Term</th><th>What it is</th><th>What to watch</th></tr>{crows}</table>
<h2>Supporting terms</h2><table><tr><th>Term</th><th colspan="2">What it is</th></tr>{srows}</table></div></body></html>'''
open(f'{SP}/units.html','w',encoding='utf-8').write(doc)
