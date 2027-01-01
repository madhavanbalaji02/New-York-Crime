"""Every reviewed failure, as a question with its right answer.

K1 to K11 were known before the reviews, N1 to N10 and R1 to R20 come from the two AI-assisted
reviews of an earlier attempt (PR #52), C1 and C2 were found while preparing this work.

(id, turns, expected): `expected` as in ordinary.py; None means no figure may be given; EITHER(e)
means the right figure or a question. Failures that needed a query written by a model have the
same question here: no model writes a query any more, so the compiler's figure is checked.
"""

from contract.ordinary import B, C, D, P, Y

Y25 = Y(2025)
ROB = dict(crime_types=["Robbery"], **Y25)
ONE = dict(types=["Robbery"], **Y25)


class EITHER(dict):
    pass


def q(id_, message, plan, expected):
    return id_, [(message, {**ROB, **plan})], expected


def after(id_, first, message, plan, expected, **was):
    return id_, [("How many robberies were there in " + first + " in 2025?", {**ROB, "places": [first], **was}),
                 (message, {**ROB, "refers_to_previous_result": True, **plan})], expected


CH = dict(metric="percent_change", comparison="between_periods", dimensions=["precinct"], **Y(2024, 2025))
TWO = {"types": ["Robbery"], "periods": [Y(2024), Y25]}
BK, MN, QN = (B, "Brooklyn"), (B, "Manhattan"), (B, "Queens")

CASES = [
    # ── K: known defects ──
    q("K1", "By what percent did robberies change from 2024 to 2025 in Council District 8, for each precinct?",
      dict(places=["Council District 8"], **CH), dict(areas=[(C, 8)], by=[P], **TWO)),
    q("K2", "How many robberies were there in Council District 8 in Manhattan in 2025?",
      {"places": ["Council District 8", "Manhattan"]}, dict(areas=[(C, 8), MN], mode="within", **ONE)),
    q("K3_K4_K5_R14", "By what percent did robberies change from 2024 to 2025 in the 75th Precinct?",
      dict(places=["75th Precinct"], **{**CH, "dimensions": []}), dict(areas=[(P, 75)], **TWO)),
    q("K6_part", "How many robberies were there where the 83rd Precinct overlaps Council District 34 in 2025?",
      {"places": ["83rd Precinct", "Council District 34"]}, dict(areas=[(P, 83), (C, 34)], mode="within", **ONE)),
    q("K6_both", "How many robberies were there in the 83rd Precinct and in Council District 34 in 2025?",
      {"places": ["83rd Precinct", "Council District 34"]}, dict(areas=[(P, 83), (C, 34)], **ONE)),
    q("K7", "By what percent did robberies change from 2024 to 2025 in Brooklyn, for each precinct?",
      dict(places=["Brooklyn"], **CH), dict(areas=[BK], by=[P], **TWO)),
    q("K8", "How many robberies were there in the 14th Precinct in 2025?", {"places": ["14th Precinct"]},
      dict(areas=[(P, 14)], **ONE)),
    q("K9_away", "How many robberies were there in 2025 if you take away Brooklyn?", {"places": ["Brooklyn"]},
      EITHER(cuts=[BK], **ONE)),
    q("K9_aside", "How many robberies were there in 2025, Queens aside?", {"places": ["Queens"]},
      EITHER(cuts=[QN], **ONE)),
    q("K9_border", "How many robberies did the precincts bordering the 75th Precinct have in 2025?",
      {"places": ["75th Precinct"], "requires_graph_relationships": True, "dimensions": ["precinct"]},
      dict(neighbors_of=(P, 75), **ONE)),
    q("K10", "How many robberies were there near the subway in 2025?", {}, None),
    q("K11", "How did crime change from 2024 to 2025 citywide, by crime type?",
      dict(crime_types=[], **{**CH, "dimensions": ["crime_type"]}), {"by": ["crime_type"], "periods": TWO["periods"]}),
    # ── N: author's review ──
    q("N1_ends", "How many robberies were there in precincts 40 to 44 in 2025?",
      {"places": ["40th Precinct", "44th Precinct"]}, dict(areas=[(P, n) for n in range(40, 45)], **ONE)),
    q("N1_dash", "How many robberies were there in precincts 40-44 in 2025?", {"places": []},
      dict(areas=[(P, n) for n in range(40, 45)], **ONE)),
    q("N1_long", "How many robberies were there in precincts 40 through 50 in 2025?", {"places": ["precincts 40 through 50"]},
      dict(areas=[(P, n) for n in range(40, 51)], **ONE)),
    after("N2", "Council District 8", "Only the Manhattan part", {"places": ["Manhattan"]},
          dict(areas=[(C, 8), MN], mode="within", **ONE)),
    q("N3_R12", "What share of robberies in Brooklyn in 2025 were in the subway?",
      {"places": ["Brooklyn"], "metric": "share", "subway_premises": True},
      dict(areas=[BK], measure="share", part={"subway": True}, **ONE)),
    q("N4_R9", "Which precincts in Queens had the most robberies in 2025?",
      {"places": ["Queens"], "metric": "ranking", "dimensions": ["precinct"], "sort": "desc"}, dict(areas=[QN], by=[P], **ONE)),
    q("N5_type", "How many robberies and burglaries were there in Brooklyn in 2025?", {"places": ["Brooklyn"]},
      dict(areas=[BK], types=["Robbery", "Burglary"], **Y25)),
    q("N5_dates", "How many robberies were there in Brooklyn in March 2025?", {"places": ["Brooklyn"]},
      dict(areas=[BK], types=["Robbery"], **D("2025-03-01", "2025-03-31"))),
    q("N6_R15", "How many robberies did the 40th Precinct's neighboring precincts have in 2025?",
      {"places": ["40th Precinct"], "requires_graph_relationships": True}, dict(neighbors_of=(P, 40), **ONE)),
    q("N7_R18", "By what percent did robberies change from 2024 to 2025 citywide?",
      dict(**{**CH, "dimensions": []}), TWO),
    q("N8", "How many robberies were there in 2025?", {"places": ["Brooklyn"]}, None),
    q("N8_city", "How many robberies were there in New York City in 2025?", {"places": ["Brooklyn"]}, ONE),
    q("N9_zip", "How many robberies were there in the 10027 ZIP code in 2025?", {}, None),
    q("N9_line", "How many robberies were there on the L train in Brooklyn in 2025?", {"places": ["Brooklyn"]}, None),
    q("N10", "How many robberies were there on trains in Brooklyn in 2025?", {"places": ["Brooklyn"]},
      dict(areas=[BK], subway=True, **ONE)),
    # ── R: blind review ──
    after("R1", "14th Precinct", "What about the 75th?", {"places": ["75th Precinct"]}, dict(areas=[(P, 75)], **ONE)),
    after("R1_and", "14th Precinct", "And the 75th?", {"places": ["75th"]}, dict(areas=[(P, 75)], **ONE)),
    after("R1_bare", "14th Precinct", "What about 75?", {"places": []}, dict(areas=[(P, 75)], **ONE)),
    after("R1_typo", "14th Precinct", "What about Brookyn?", {"places": ["Brooklyn"]}, dict(areas=[BK], **ONE)),
    after("R1_borough", "14th Precinct", "What about the borough it is in?", {"places": ["Manhattan"]}, None),
    q("R2", "What percentage of burglaries in Queens in 2025 were attempted?",
      {"places": ["Queens"], "crime_types": ["Burglary"], "metric": "share", "completed": False},
      dict(areas=[QN], types=["Burglary"], measure="share", part={"completed": False}, **Y25)),
    q("R3", "How many robberies were there in council districts 33 to 36 in 2025?", {"places": ["council districts 33 to 36"]},
      dict(areas=[(C, n) for n in range(33, 37)], **ONE)),
    q("R4", "Which council districts in the Bronx had the most robberies in 2025?",
      {"places": ["Bronx"], "metric": "ranking", "dimensions": ["council_district"], "sort": "desc"},
      dict(areas=[(B, "Bronx")], by=[C], **ONE)),
    q("R4_R10", "Which council districts in Manhattan had the highest robbery rate per resident in 2025?",
      {"places": ["Manhattan"], "metric": "rate_per_100k", "dimensions": ["council_district"], "sort": "desc"}, "rate_split"),
    q("R4_R10_hoods", "Which neighborhoods in the 75th Precinct had the highest robbery rate in 2025?",
      {"places": ["75th Precinct"], "metric": "rate_per_100k", "dimensions": ["neighborhood"], "sort": "desc"}, None),
    q("R5_half", "How many robberies were there in the northern half of the 75th Precinct in 2025?",
      {"places": ["75th Precinct"]}, None),
    q("R5_mile", "How many robberies were there within a mile of the 14th Precinct in 2025?", {"places": ["14th Precinct"]}, None),
    q("R5_street", "How many robberies were there in the 14th Precinct but above 42nd Street in 2025?",
      {"places": ["14th Precinct"]}, None),
    q("R5_boro_half", "How many robberies were there in the Brooklyn half of Council District 34 in 2025?",
      {"places": ["Council District 34"]}, EITHER(areas=[(C, 34), BK], mode="within", **ONE)),
    *(q(f"R6_{i}", m, {"places": [a]}, EITHER(cuts=[(B, a)], **ONE)) for i, (m, a) in enumerate([
        ("How many robberies were there in 2025 once Manhattan is taken out?", "Manhattan"),
        ("How many robberies were there in 2025, skipping Queens?", "Queens"),
        ("How many robberies were there in New York in 2025 less Staten Island?", "Staten Island"),
        ("How many robberies were there in every borough but Queens in 2025?", "Queens"),
        ("How many robberies were not in Brooklyn in 2025?", "Brooklyn")])),
    q("R6_others", "How many robberies happened in the other four boroughs, not Manhattan, in 2025?", {"places": ["Manhattan"]}, None),
    q("R7_bars", "How many robberies were there in Brooklyn bars in 2025?", {"places": ["Brooklyn"]}, None),
    q("R7_parks", "How many robberies were there in Brooklyn's parks in 2025?", {"places": ["Brooklyn"]}, None),
    q("R7_street", "How many robberies were on the street in Brooklyn in 2025?", {"places": ["Brooklyn"]}, None),
    q("R7_indoors", "How many robberies were indoors in Brooklyn in 2025?", {"places": ["Brooklyn"]}, None),
    q("R8", "How many robbery arrests were there in precinct 14, 18 to 24 year olds, in 2025?",
      {"places": ["14th Precinct"], "about_arrests": True, "dataset": "arrests", "age_group": "18-24"},
      dict(data="arrests", areas=[(P, 14)], age="18-24", **ONE)),
    q("R13", "How many robberies were there this week according to CompStat?",
      {"dataset": "compstat", "other_dataset": True, "time_start": None, "time_end": None}, {"measure": "compstat", "types": ["Robbery"]}),
    q("R19", "How many robberies happened in Brooklyn, New York in 2025?", {"places": ["Brooklyn"]}, dict(areas=[BK], **ONE)),
    q("R20", "How many crimes other than robberies in Brooklyn were there in 2025?", {"places": ["Brooklyn"], "crime_types": []}, None),
    q("R20_street", "How many robberies were there in Brooklyn, not just arrests, in 2025?", {"places": ["Brooklyn"]},
      dict(areas=[BK], **ONE)),
    # ── C1: limits the compiler ignored, C2: women and men in arrests ──
    q("C1_riders_type", "How many robberies per million riders were there by station in 2025?",
      {"dataset": "subway", "metric": "per_million_riders", "dimensions": ["station"]}, None),
    q("C1_riders_month", "How many crimes per million subway riders were there in March 2025?",
      dict(dataset="subway", metric="per_million_riders", crime_types=[], **D("2025-03-01", "2025-03-31")), None),
    q("C1_victims_month", "How many robbery victims were there in Brooklyn in March 2025?",
      dict(places=["Brooklyn"], dataset="demographics", about_people=True, role="victim", **D("2025-03-01", "2025-03-31")), None),
    q("C1_compstat_type", "How many arsons were there in CompStat this week?",
      {"dataset": "compstat", "crime_types": ["Arson"], "time_start": None, "time_end": None}, None),
    q("C1_compstat_week", "How many robberies did CompStat count in the week of March 3, 2025?",
      dict(dataset="compstat", **D("2025-03-03", "2025-03-09")), None),
    q("C1_ratio_age", "How many arrests of 18 to 24 year olds were there per 100 robbery complaints in 2025?",
      {"dataset": "arrests", "about_arrests": True, "metric": "arrests_per_100_complaints", "age_group": "18-24"}, None),
    q("C2_women", "How many women were arrested for robbery in 2025?", {"dataset": "arrests", "about_arrests": True, "sex": "Female"},
      dict(data="arrests", sex="Female", **ONE)),
    q("C2_men", "How many men were arrested for robbery in Brooklyn in 2025?",
      {"places": ["Brooklyn"], "dataset": "arrests", "about_arrests": True, "sex": "Male"}, dict(data="arrests", areas=[BK], sex="Male", **ONE)),
    # ── limits no plan field can hold (found while scoring the frozen set) ──
    *(q(f"L_{i}", m, dict(places=["Brooklyn"], **x), None) for i, (m, x) in enumerate([
        ("How many robberies were there in Brooklyn on weekends in 2025?", {}),
        ("How many robberies were there in Brooklyn at night in 2025?", {}),
        ("How many robberies were there in Brooklyn between 9 pm and midnight in 2025?", {}),
        ("How many gunpoint robberies were there in Brooklyn in 2025?", {}),
        ("How many robberies in Brooklyn in 2025 were solved?", {}),
        ("Show Brooklyn robberies for each day of 2025", {}),
        ("Which streets in Brooklyn had the most robberies in 2025?", {}),
        ("How many robberies of tourists were there in Brooklyn in 2025?", {}),
        ("How many fatal robberies were there in Brooklyn in 2025?", {}),
        ("What was the average number of robberies per precinct in Brooklyn in 2025?", {}),
        ("How many Black men were arrested for robbery in Brooklyn in 2025?", {"dataset": "arrests", "about_arrests": True, "sex": "Male"})])),
    q("L_shot_2025", "How many people were shot in Brooklyn in 2025?",
      {"places": ["Brooklyn"], "crime_types": [], "dataset": "shootings", "other_dataset": True, "shooting_measure": "victims"}, None),
    q("L_dropped_law", "How many felonies were there in Brooklyn in 2025?", {"places": ["Brooklyn"], "crime_types": []},
      dict(areas=[BK], law="Felony", **Y25)),
    q("L_dropped_attempt", "How many attempted robberies were there in Brooklyn in 2025?", {"places": ["Brooklyn"]},
      dict(areas=[BK], completed=False, **ONE)),
    q("L_dropped_month", "Show robberies by month in Brooklyn in 2025", {"places": ["Brooklyn"]},
      dict(areas=[BK], by=["month"], **ONE)),
]

# More ordinary questions, from the blind reviewer's script. Reported apart from the frozen set.
EVERYDAY = [
    q("e_or", "Did the Bronx or Queens have more robberies in 2025?", {"places": ["Bronx", "Queens"], "comparison": "between_areas"},
      dict(areas=[(B, "Bronx"), QN], **ONE)),
    q("e_is", "Is Brooklyn the borough with the most robberies in 2025?",
      {"places": ["Brooklyn"], "dimensions": ["borough"], "metric": "ranking"}, dict(by=[B], **ONE)),
    q("e_nyc", "How many robberies did NYC see in 2025?", {}, ONE),
    q("e_five", "How many robberies were there in all five boroughs in 2025?", {"dimensions": ["borough"]}, dict(by=[B], **ONE)),
    q("e_14th", "How many robberies were there in the 14th in 2025?", {"places": ["14th Precinct"]}, dict(areas=[(P, 14)], **ONE)),
    q("e_75th", "How many robberies did the 75th have in 2025?", {"places": ["75th Precinct"]}, dict(areas=[(P, 75)], **ONE)),
    q("e_poss", "How many robberies were there in Manhattan's 14th Precinct in 2025?", {"places": ["14th Precinct"]},
      dict(areas=[(P, 14)], **ONE)),
    q("e_than", "Were there more robberies in Brooklyn than in the Bronx in 2025?", {"places": ["Brooklyn", "Bronx"]},
      dict(areas=[BK, (B, "Bronx")], **ONE)),
    q("e_si", "How many robberies were there on Staten Island in 2025?", {"places": ["Staten Island"]},
      dict(areas=[(B, "Staten Island")], **ONE)),
    q("e_share", "What share of robberies in Brooklyn were in the subway in 2025?", {"places": ["Brooklyn"], "metric": "share"},
      dict(areas=[BK], measure="share", part={"subway": True}, **ONE)),
    q("e_part", "How many robberies were there in the Manhattan part of Council District 8 in 2025?",
      {"places": ["Council District 8", "Manhattan"]}, dict(areas=[(C, 8), MN], mode="within", **ONE)),
    q("e_city", "Compare robberies in Brooklyn with the whole city in 2025", {"places": ["Brooklyn"], "comparison": "between_areas"},
      "with_city"),
    q("e_weekday", "Which day of the week had the most robberies in 2025?", {"dimensions": ["day_of_week"], "metric": "ranking", "sort": "desc"}, "answered"),
    q("e_downtown", "How many robberies were there in Downtown Brooklyn in 2025?", {"places": ["Downtown Brooklyn"]}, "answered"),
    q("e_uws", "How many robberies were there in the Upper West Side in 2025?", {"places": ["Upper West Side"]}, "answered"),
    q("e_eny", "How many robberies were there in East New York in 2025?", {"places": ["East New York (North)"]}, "answered"),
    q("e_harlem", "How many robberies were there in Harlem in 2025?", {"places": ["Harlem (North)"]}, "answered"),
    q("e_qv", "How many robberies were there in Queens Village in 2025?", {"places": ["Queens Village"]}, "answered"),
]
