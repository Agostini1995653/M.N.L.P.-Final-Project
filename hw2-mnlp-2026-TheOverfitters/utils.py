import json

def from_jsonl_to_dict(filename):
    if type(filename) != str or filename == "":
        raise Exception("filename must be a not empty string.")
    
    mydict = {}
    with open(filename, "r") as f:
        for row in f: 
            entry = json.loads(row)
            qid, chunklist = next(iter(entry.items()))
            mydict[qid] = chunklist
            
    return mydict

