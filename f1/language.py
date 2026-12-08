"""Rule-based routing and a separate neural embedding classifier."""
import re
import unicodedata

EXAMPLES = {
 "driver_race_points": ["individual driver's points at one race edition", "how many points did he earn at this Grand Prix", "points haul at a particular race for one driver"],
 "driver_season": ["driver season points wins and podiums", "how many points did a driver score", "count his trips to the podium this season"],
 "driver_circuit": ["driver record at this track", "how many wins does the driver have at a circuit", "podiums for a driver at Silverstone"],
 "team_points": ["team points in a season", "how many wins did the constructor earn", "total points for Ferrari in the championship"],
 "reliability": ["how often did the team finish", "reliability and classified entries for a constructor", "team finish rate over this period"],
 "head_to_head": ["compare teammates in their shared races", "who finished ahead more often", "head to head between two drivers"],
 "race_podium": ["who won the grand prix", "which drivers stood on the race podium", "top three finishers in the race"],
 "race_venue": ["where was the grand prix held", "which track hosted the race", "name the city and country of the grand prix"],
 "grid_gains": ["who gained most places from grid to finish", "biggest climb from starting position", "most positions made up in the race"],
 "fastest_stop": ["who recorded the fastest pit stop", "quickest visit to the pits", "minimum pit stop duration at a race"],
 "season_leader": ["season leader on grand prix points", "who topped the points table", "highest scoring driver of the season"],
 "prediction": ["predict a driver's podium chance", "will the driver finish in the top three", "forecast a podium using the starting grid"],
 "out_of_scope": ["what is the weather forecast", "who earned the biggest salary", "give me a football score", "how do I cook pasta", "what tyres and strategy did the team use"]
}

def norm(text):
    text = re.sub("[–—−‑]", " ", text)
    plain = unicodedata.normalize("NFKD",text.casefold()).encode("ascii","ignore").decode()
    return " ".join(re.findall(r"[a-z0-9]+",plain))

OOS = r"\b(weather|rain|salary|salaries|paid|football|soccer|recipe|cook|movie|politic\w*|president|stock|betting|tyres?|tires?|compound|temperature|girlfriend|engine power|telemetry|guitar|basketball|livery|paint|net worth|tennis|bitcoin)\b"
SPRINT_QUALIFIER = r"\b(?:including|include|counting|with|excluding|exclude|without)\s+(?:the\s+)?sprints?(?:\s+points?)?\b"
GP_ONLY = r"\b(?:(?:grands? prix|gps?)(?: races?)? (?:points?|only)|(?:excluding|exclude|without) (?:the )?sprints?|race points only)\b"
RULES = [
 ("out_of_scope",OOS),
 ("prediction",r"\b(predict\w*|forecast\w*|probabilit\w*|odds|likely|likelihood|chance\w*|will .*(podium|top (three|3))|could .*podium)\b"),
 ("fastest_stop",r"\b(pit ?stops?|pits|pit lane visit|service time|pit visit)\b"),
 ("grid_gains",r"\b(gain\w*|climb\w*|moved up|made up|improved|gainer|advanced|jump(?:ed)?|made the most progress)\b"),
 ("head_to_head",r"\b(head to head|ahead|teammates?|team mates?|versus|vs|outfinish\w*|outscor\w*|beat|shared races)\b"),
 ("reliability",r"\b(reliab\w*|classified|finish rate|completion|finish(ed)? (rate|share)|often .*finish|reach\w* the flag|finish percentage)\b"),
 ("race_venue",r"\b(where|venue|host\w*|location|which (city|country|track|circuit)|what (city|country|track|circuit))\b"),
 ("season_leader",r"\b(leader\w*|led|most points|highest scor\w*|highest .*points|topped|top .*points|points crown|leading scorer)\b"),
 ("race_podium",r"\b(who won|winner|victor|podium lineup|top (3|three)|finishers|took (victory|the win)|who .*podium|who .*won|first three)\b"),
]

def rules(text, slots):
    s=re.sub(SPRINT_QUALIFIER, " ", norm(text))
    if re.search(r"\b(tickets?|admission|book seats?|merchandise|hotel)\b", s):
        return "out_of_scope"
    if re.search(r"\b(indycar|indy 500|nascar|formula e|motogp|lottery|fastest lap|sprints?|world cup)\b",s):
        return "out_of_scope"
    if re.search(r"\b(pit ?stops?|pits)\b",s) and re.search(r"\b(how many|number of|average|mean|longest|slowest|most stops)\b",s):
        return "out_of_scope"
    for label, pattern in RULES:
        if (label == "race_venue" and slots.get("driver") and (slots.get("event") or slots.get("circuit"))
                and re.search(r"\b(starting grid|grid position|start|finish|finished|finishing position)\b", s)):
            return "driver_race_points"
        if re.search(pattern,s):
            return label
    if re.search(r"\b(points?|wins?|won|podiums?|victories|record|results|scor\w*|tall\w*|top three|rostrum)\b",s):
        if re.search(r"\bpoints?\b", s) and slots.get("driver") and (slots.get("event") or slots.get("circuit")):
            return "driver_race_points"
        if slots.get("circuit") and slots.get("driver"):
            return "driver_circuit"
        if slots.get("team") and not slots.get("driver"):
            return "team_points"
        return "driver_season"
    return "clarify"

class Embeddings:
    def __init__(self, minimum=.34, margin=.045):
        import numpy as np
        from sentence_transformers import SentenceTransformer
        self.model=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",device="cpu")
        self.minimum, self.margin=minimum,margin
        self.labels=list(EXAMPLES)
        self.examples=[self.model.encode(EXAMPLES[k],normalize_embeddings=True) for k in self.labels]

    def predict(self, text, slots=None):
        import numpy as np
        vector=self.model.encode(text,normalize_embeddings=True)
        ranked=sorted(((float(np.max(ref @ vector)),label) for ref,label in zip(self.examples,self.labels)),reverse=True)
        (best,label),(second,_) = ranked[:2]
        if re.search(OOS,norm(text)):
            return "out_of_scope"
        if best < self.minimum or best-second < self.margin or label=="out_of_scope":
            return "clarify"
        return label
