"""F1..DISCUSS_ASPECT are copied from QUAIL-B; SCORES are ours, for ranking."""
F1 = 'Judge strictly from the review above whether it mentions at least one positive aspect of the movie.\n\n{0}\n\nInstruction: answer TRUE if the review mentions at least one positive aspect of the movie, FALSE otherwise.'
F4 = 'Judge strictly from the review above whether it discusses the ending of the movie.\n\n{0}\n\nInstruction: answer TRUE if the review discusses the ending of the movie, FALSE otherwise.'
F5 = 'Judge strictly from the review above whether it mentions any specific actor or actress by name.\n\n{0}\n\nInstruction: answer TRUE if the review mentions a specific actor or actress by name, FALSE otherwise.'
DISCUSS_ASPECT = 'Does the review in DOCUMENT {0} discuss the movie aspect in DOCUMENT {1}?'
SCORES = {
 "review.discusses_ending": "Does this review discuss the ending of the movie? {0}",
 "review.mentions_named_actor": "Does this review mention a specific actor or actress by name? {0}",
 "review.mentions_positive_aspect": "Does this review mention at least one positive aspect of the movie? {0}",
 "aspect.the acting": "Does this review discuss the acting of the movie? {0}",
 "aspect.the plot": "Does this review discuss the plot of the movie? {0}",
 "aspect.the directing": "Does this review discuss the directing of the movie? {0}",
 "aspect.the cinematography": "Does this review discuss the cinematography of the movie? {0}",
 "aspect.the soundtrack": "Does this review discuss the soundtrack of the movie? {0}",
 "aspect.the pacing": "Does this review discuss the pacing of the movie? {0}",
 "aspect.the ending": "Does this review discuss the ending of the movie? {0}",
 "aspect.the dialogue": "Does this review discuss the dialogue of the movie? {0}",
 "aspect.the special effects": "Does this review discuss the special effects of the movie? {0}",
 "aspect.the character development": "Does this review discuss the character development of the movie? {0}",
 "aspect.the screenplay": "Does this review discuss the screenplay of the movie? {0}",
 "aspect.the editing": "Does this review discuss the editing of the movie? {0}"
}
