import random
LABELS = ('Routine','Moderate','Critical')
# Each scenario family belongs to exactly one split.
SCENARIOS = {
 'train': [
 ['Attendance register updated','Equipment inventory completed','Volunteer roster finalized','Patient discharged after recovery','Shelter inspection completed','Supply delivery acknowledged'],
 ['Water reserves running low','Additional blankets needed before nightfall','Minor wound needs dressing','Generator fuel will run out tomorrow','Shelter nearing capacity','Road partially obstructed'],
 ['Patient stopped breathing','People trapped beneath collapsing building','Fire spreading through occupied shelter','Severe bleeding cannot be controlled','Flood water rapidly rising around stranded families','Oxygen supply exhausted for ventilated patient']],
 'validation': [
 ['Daily logistics summary filed','Routine radio check completed'],
 ['Food stocks may run out by evening','Nonurgent vehicle repair required'],
 ['Child swept away by flood current','Unconscious casualty has no pulse']],
 'test': [
 ['Medical team completed scheduled training','Relief camp registration list archived'],
 ['Sanitation facilities need servicing soon','Backup batteries need replacement this week'],
 ['Landslide has buried occupied houses','Multiple casualties suffering severe breathing difficulty']]
}

def dataset(split):
    rows=[]
    for label, scenarios in enumerate(SCENARIOS[split]):
        for scenario in scenarios:
            for location in ('Camp 1','North Gate','Field Station','School Shelter','Sector 5','Relief Center'):
                for template in ('{s} at {l}.','Report from {l}: {s}.','Field update, {l}: {s}.'):
                    rows.append((template.format(s=scenario,l=location),label))
    random.Random(42).shuffle(rows)
    return rows
