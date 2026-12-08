"""Resolve aliases to stable MS2 IDs. Ambiguous aliases stay unresolved."""
import csv
import os
import re
from collections import defaultdict
from pathlib import Path
from .language import norm


class Catalog:
    def __init__(self, directory=None):
        directory=Path(directory or os.getenv("F1_DATA","data"))
        self.alias={k:defaultdict(set) for k in ("driver","team","circuit","event")}
        self.names={k:{} for k in self.alias}
        self.races=[]
        def rows(name):
            with (directory/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
                return list(csv.DictReader(f))
        def add(kind, key, name, *aliases):
            self.names[kind][key]=name
            for alias in (name,*aliases):
                a=norm(alias)
                if a and a!="n":
                    self.alias[kind][a].add(key)
        for d in rows("drivers"):
            add("driver",int(d["driverId"]),d["forename"]+" "+d["surname"],d["surname"],d["driverRef"].replace("_"," "))
        for t in rows("constructors"):
            add("team",int(t["constructorId"]),t["name"],t["constructorRef"].replace("_"," "),t["name"].replace(" ",""))
        for alias,base in [("mercedes amg","mercedes"),("redbull","red bull"),("red bull racing","red bull"),("scuderia ferrari","ferrari")]:
            self.alias["team"][alias].update(self.alias["team"].get(base,set()))
        for c in rows("circuits"):
            add("circuit",int(c["circuitId"]),c["name"],c["location"],c["circuitRef"].replace("_"," "))
        final_round = {}
        for r in rows("races"):
            name=r["name"]
            add("event",name,name,re.sub(" Grand Prix$","",name))
            self.races.append((int(r["year"]),name,int(r["circuitId"]),int(r["raceId"]),r["date"]))
            year = int(r["year"])
            final_round[year] = max(final_round.get(year, (0, 0)), (int(r["round"]), int(r["raceId"])))
        final_year = {race_id: year for year, (_, race_id) in final_round.items()}
        self.final_points = {}
        for entity, column, filename in (("driver", "driverId", "driver_standings"),
                                         ("team", "constructorId", "constructor_standings")):
            by_year = defaultdict(dict)
            for row in rows(filename):
                year = final_year.get(int(row["raceId"]))
                if year is not None:
                    by_year[year][int(row[column])] = float(row["points"])
            self.final_points[entity] = by_year
        for kind,aliases in self.alias.items():
            self.alias[kind]={a:sorted(ids) for a,ids in aliases.items() if ids}
        self.patterns={k:re.compile(r"\b(?:"+ "|".join(map(re.escape,sorted(v,key=len,reverse=True)))+r")\b") for k,v in self.alias.items()}

    def extract(self,text):
        s=norm(text)
        slots,ambiguous={},{}
        for kind,pattern in self.patterns.items():
            found=[]
            driver_mentions=[]
            for m in pattern.finditer(s):
                if kind=="driver" and m.group() in self.alias["team"]:
                    continue
                ids=self.alias[kind][m.group()]
                if kind=="driver":
                    if ids not in driver_mentions:
                        driver_mentions.append(ids)
                    continue
                # In ordinary text "and", "the", etc. never stand for driver initials.
                if len(ids)>1:
                    ambiguous[kind]=ids
                elif ids[0] not in found:
                    found.append(ids[0])
            if found:
                slots[kind]=found[0]
                if kind=="driver" and len(found)>1:
                    slots["other"]=found[1]
                if kind in ambiguous and found[0] in ambiguous[kind]:
                    del ambiguous[kind]
            if kind=="driver":
                for slot,ids in zip(("driver","other"),driver_mentions):
                    if len(ids)==1:
                        slots[slot]=ids[0]
                    else:
                        ambiguous[slot]=ids
        if slots.get("event"):
            ambiguous.pop("circuit",None)
        years=[int(y) for y in re.findall(r"\b(?:18|19|20|21)\d{2}\b",s)]
        if years:
            first,last=years[0],years[-1]
            if re.search(r"\b(before|prior to|earlier than)\s+"+str(first),s):
                slots.update(start=0,end=first-1,year=None)
            elif re.search(r"\b(after|since)\s+"+str(first),s):
                slots.update(start=first+int("after" in s),end=9999,year=None)
            else:
                slots.update(start=min(first,last),end=max(first,last),year=first if len(years)==1 else None)
        return slots,ambiguous

    def event(self,slots):
        year=slots.get("year")
        name=slots.get("event")
        circuit=slots.get("circuit")
        return [r for r in self.races if r[0]==year and (r[1]==name if name else r[2]==circuit)]

    def display(self,slots):
        return {k:self.names.get("driver" if k=="other" else k,{}).get(v,v) for k,v in slots.items() if v is not None}
