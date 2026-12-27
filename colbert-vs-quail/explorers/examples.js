window.EXAMPLES = {
 "note": "ColBERT gets keywords and Quail gets a question. Keywords worked better than full questions for this ColBERT model (average ranking score 0.81 vs 0.75 on the 15 movie questions).",
 "boxes": {
  "prep.py": {
   "share": "686 of 5,000 reviews are YES (14%)",
   "asks": [
    [
     "ColBERT",
     "soundtrack"
    ],
    [
     "Quail",
     "Does this review discuss the soundtrack of the movie?"
    ]
   ],
   "rows": [
    {
     "text": "... add that it has a killer soundtrack.",
     "yes": true
    },
    {
     "text": "Kept my attention from start to finish. Great performances added to this ...",
     "yes": false
    }
   ]
  },
  "prep_rare.py": {
   "share": "67 of 500 claims are YES (13%)",
   "asks": [
    [
     "ColBERT",
     "date year"
    ],
    [
     "Quail",
     "Does this claim contain a specific date or year?"
    ]
   ],
   "rows": [
    {
     "text": "Saratoga is an American film from 1937.",
     "yes": true
    },
    {
     "text": "The Boston Celtics play their home games at TD Garden.",
     "yes": false
    }
   ]
  },
  "prep_react.py": {
   "share": "20 of 500 reports are YES (4%)",
   "asks": [
    [
     "ColBERT",
     "Dysuria"
    ],
    [
     "Quail",
     "Did the patient in the report in DOCUMENT {0} experience the reaction Dysuria?\n  {0} = the report"
    ]
   ],
   "tip": "Keeping the reaction as a separate document gave worse results.",
   "rows": [
    {
     "text": "... Due to dysuria and microhematuria, he had received treatment with orally administered mecillinam for a suspected urinary tract infection. ...",
     "yes": true
    }
   ]
  }
 }
};
