"""rq3: the RQ3 analysis (does pooling corpora that do not agree make an AI learn the differences between corpora
instead of child development?). RQ3Data reads the training samples of mlu-replicate-ai (pair C), KIDEVAL's database
(KidevalDatabase: the training samples of kideval-engu-toyplay-ai) and the test samples, and KidevalNorm gives the
kideval-table score from KIDEVAL's table. NormModel makes both AIs with the same recipe of small neural networks
(NormNetwork) and gives their scores. RQ3Result compares the scores on the test samples, and SameNetwork counts the
result again with each AI made with the other AI's version of the network; RQ3Excel and RQ3Report save the results.
SyntheticChildren (synthetic children, labelled by our rule on Brown's stages and by Miller & Chapman 1981, and
judged by the three norms) and SyntheticReport make the test on synthetic children. RQ3AIs reads the training samples
and makes or reads the two AIs. The three steps (main-rq3.py runs all three): RQ3TrainAI (step 1,
main-rq3-train-ai.py), RQ3TestAISynth (step 2, main-rq3-test-ai-synth.py), RQ3TestAIReal (step 3,
main-rq3-test-ai-real.py)."""
