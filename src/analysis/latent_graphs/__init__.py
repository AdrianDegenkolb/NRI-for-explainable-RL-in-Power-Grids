"""
Latent-graph analyses of "RAPPO on 36 Final" (Obsidian note), on fixed Tutor state sets:

    states                 fixed val/test state sets with prior, Tutor action and covariates (section 2)
    recording              edge probabilities and policies of one model on a state set
    variance               mean graphs, seed agreement and the seed x state variance split (3.1, 3.2)
    agreement              graph agreement vs action agreement, Junior vs Senior (3.3, 3.4)
    integrated_gradients   edge attributions of the Tutor action's log-probability (4.1)
    graph_ablation         policies with the graph replaced by mean graph, prior or shuffled pairs (4.2)
    bootstrap              confidence intervals by resampling whole chronics

Run by experiments/rappo36_analysis.py.
"""
