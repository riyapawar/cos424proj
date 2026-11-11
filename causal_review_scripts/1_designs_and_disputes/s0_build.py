import sys,pickle; sys.path.insert(0,"/Users/mpineroj/Work/Courses/COS-424/code/agent-swarm/cos424proj-roles/src")
from pathlib import Path
from swarmroles import load, features
ex=load.load_export(Path("/Users/mpineroj/Work/Courses/COS-424/code/agent-swarm/cos424proj-roles/data/raw"))
s=features.build_saves(ex)
pickle.dump((s,ex.revisions,ex.events,ex.pages,ex.labels),open("/private/tmp/claude-501/-Users-mpineroj-Work-Courses-COS-424-code-agent-swarm--claude-worktrees-causal-analysis-review-6da27f/5f5446ef-6884-4a89-a829-7b308869860b/scratchpad/saves.pkl","wb"))
print(s.shape, list(s.columns))
print(ex.revisions.columns.tolist())
print(ex.revisions[['diff_base_reason']].value_counts(dropna=False).head(10))
print(ex.events.columns.tolist())
