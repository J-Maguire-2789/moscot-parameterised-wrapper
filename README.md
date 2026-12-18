# moscot TemporalProblem wrapper + integrated epsilon and tau sweepers

This project is a parameterised "plug and play" style wrapper taking a pre-processed AnnData object through all steps of the moscot TemporalProblem pipeline. I wanted this wrapper to not only be convenient, but also informative; therefore, there are detailed explainers of key hyperparameters such as epsilon and tau; the goal in mind was to make a piece of software accessible enough for wet-lab groups to use moscot to answer their biological questions. I've also built epsilon and tau sweepers, to better justify hyperparameter choices per dataset.

[moscot publication](https://www.nature.com/articles/s41586-024-08453-2)

[moscot documentation](https://moscot.readthedocs.io/en/latest/)



# Why moscot? Why not pseudo-time?



moscot maps onto real experimental timepoints whereas pseudo-time based approaches infer a mathematically informed trajectory from the data. This makes moscot an attractive alternative for those labs that are able to run time-coursed experimental approaches. Additionally, moscot can be configured to use an unbalanced form of optimal transport which allows for a defined amount of mass (typically proliferating and/or dying cells) to escape the process. Pseudo-time approaches cannot do this by default, so having the option to allow for this mass to exit allows for an arguably more biologically faithful analysis.


# Suggested setup

```
git clone https://github.com/J-Maguire-2789/moscot-parameterised-wrapper

cd moscot-parameterised-wrapper/moscot_wrapper_files

mamba env create -f moscot-wrapper.yml

mamba activate moscot-wrapper
```
Sample dataset from the moscot paper
```
wget https://ftp.ncbi.nlm.nih.gov/geo/series/GSE132nnn/GSE132188/suppl/GSE132188_adata.h5ad.h5
```

This will get you everything necessary for the baseline version of this wrapper, using your CPU. Info on using this wrapper on GPU is below.

I developed this wrapper from a local WSL2 VM on my desktop. I also have a full guide on how to set one of these up (including GPU passthrough for using CUDA acceleration for single-cell work) which can be found here: https://github.com/J-Maguire-2789/Local-WSL2-guide-JM 

For those of you on a cluster, your hardworking IT people will have sorted most of the backend, including the GPU component. What you need to do is request a GPU for the job itself via your site's scheduler.

In either case, running moscot through a CUDA-enabled jaxlib is surprisingly simple. Check your CUDA version with `nvidia-smi` and then run `pip install --upgrade "jax[cuda13]"` (replace \[cuda13] with \[cuda12] if you have a 12.x CUDA version). Check it installed right with `import jax; print(jax.devices())` in python, and pray it prints 'CudaDevice' instead of 'CpuDevice'.

More details on this can be found here: https://docs.jax.dev/en/latest/installation.html#install-nvidia-gpu


# What do I need to run this wrapper?



\- A pre-processed AnnData object in .h5ad format.



\- QC and pre-processing steps such as data normalisation, HVG selection, and PCA embedding (or equivalent). Important note: Proliferative and apoptotic genes are necessary in 'var\_names' for the tau sweeper to function, so it is beneficial to avoid filtering these out in gene filtering; the sweeper will fall back to uniform marginals if none are present.



\- If using Ensembl IDs a gene\_symbols column must be present to allow for the swap to function.



\- Cluster labels in obs.



\- A categorical dtype timepoint column with numeric categories. It can be called whatever you'd like as long as the timepoints themselves are numeric. **This wrapper does not support non-numerical timepoints**.



\- Full wrapper functionality is currently supportive of either Mouse or Human data. This is a limitation imposed by moscot itself. However, I have included a way for alternative organism data to run with the tau sweeper, but this is as of yet untested by me due to lack of non-human or non-mouse timecoursed data (optional proliferation\_genes and apoptosis\_genes in CONFIG).



\- At least two timepoints.



# How do I use this wrapper?

1\) Specify your .h5ad file. You will see within the wrapper where to do so. It is important that the wrapper itself lives in the same folder as your data if possible.


2\) Run all cells until you see the CONFIG block, it will look like this:

CONFIG = {

&#x20;   "time\_key": "day", #replace with your timepoint equivalent e.g. "day", "timepoint".

&#x20;   "group\_key": "clusters\_fig2\_final", #replace with your desired cluster column.

&#x20;   "min\_cells": 40, #this matters for later analyses, low cell counts can warp biology, so set this by judgement according to your own data.

&#x20;   "dataset\_name": "MOSCOT mouse endocrine", #change to reflect your own dataset name

&#x20;   "organism": "mouse", #change to reflect your chosen organism.

&#x20;   "embedding\_key": "X\_pca", #change to reflect your chosen embedding e.g. X\_pca, X\_scVI, X\_pca\_harmony, X\_scanorama etc

&#x20;   "min\_link": 0.2, #this is for the Sankey plot, having no minimum will make the plot hard to read, use judgement. missing link means below threshold, not zero.

&#x20;   "proliferation\_genes": None, #optional for people with organisms other than human or mouse, this will bypass moscot's gene list (EXPERIMENTAL)

&#x20;   "apoptosis\_genes": None,

}



You can use the cell below to verify that your time\_key and group\_key are selected properly.



Note for non human or mouse users: The workaround is quite finicky and manual. You will need to curate a list of genes for both proliferation **AND** apoptosis, leaving one blank without the other will throw an **error**. It is up to you how you decide to build this list, maybe via GO terms or orthologues of human markers. I work within human biology, so I'll be of little help to you guys.



3\) Run all successive cells until you get to the epsilon sweeper. Run the sweeper and wait for it to finish computing (this will take a while on a CPU, grab a coffee or maybe go talk to a friend). Once it's finished read the output and make your choice on which epsilon to use, there are markdown comments within the notebook to help you.



4\) Run each cell until you reach the tau sweeper. Much like the epsilon sweeper, run this and wait for it to finish computing (this also takes a while on CPU, grab an additional coffee maybe). Once finished, read the output and make your choice on which tau to use, there are more markdown comments within the notebook to help you.



5\) Input your epsilon and tau choices in cell below the sweeper.



6\) Run all further cells.



7\) To re-run the wrapper with a loaded temporal problem, change "saved\_problem": None, to "saved\_problem": "outputs/your\_dataset\_name\_temporal\_problem" (you can find what you saved it as either at the end of the notebook or in your outputs folder). This will bypass anything that solves temporal problem, saving you re-doing unnecessary compute.


# How does the epsilon sweeper work?



The sweeper essentially takes a set range of different epsilons (1e-3, 1e-2, 5e-2, 0.1, 0.5, 1.0) and solves each timepoint pair sequentially on each epsilon value, then calculates the mean cost per epsilon alongside printing the transition matrix for the sharpest converging epsilon. This way you can make an informed decision on which epsilon is best for your data. There are further explanations in the wrapper about what epsilon even is and why you should care about it, but the basics are to pick the lowest epsilon that converges at acceptable compute time while also maintaining sharp transitions.



# How does the tau sweeper work?



This sweeper works in a different way to its epsilon counterpart. The design I've settled on is essentially asking at what point does the solver stop agreeing with the prior it's been handed from the proliferative and apoptotic gene scores. If you have a tau value of 1 the marginals are forced to match the growth rate prior exactly with no room for mass to enter/exit the equation, this is called balanced optimal transport. By loosening tau the solver is given a defined degree of freedom to allow mass to fluctuate.



The issue is that tau relaxation is set somewhat arbitrarily, so I wanted to provide a way to fit the relaxation to each dataset that enters the wrapper. Here, the posterior growth rates are used to calculate the mean difference with the prior across a defined range (1.0, 0.99, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5) which allows the user to see the point at which the solver has that disagreement with the prior. The correlation between the prior and posterior growth rates is also computed, to provide a fall-back point for the user to decide based on their dataset. The wrapper goes into further detail on how to pick tau using this method, but at a basic level the user should choose the lowest tau that still holds agreement with the prior.



This method has been tested on two datasets so far, with one having a defined 'elbow' curve-like structure for growth\_drift and the other relying more on growth\_correlation to make the choice. I will likely update this as I test more datasets. Feel free to contribute your own observations as well!



# Outputs



\- figures/: Sankey plot as a standalone HTML, self-transition plot as a .png and .pdf file.



\- outputs/: Long format transitions .CSV file, an \_eps\_results.CSV file, a \_tau\_results.CSV file, a processed post-moscot .h5ad file, and a saved temporal\_problem (so that CPU users don't spend 30+ minutes recomputing each time).



\- outputs/couplings/: a sparsified .npz file for each timepoint pair (sparsified at 99% mass, and also still quite large as optimal transport couplings are very dense).





# Known limitations



\- Non human or mouse user workaround for the tau sweeper is not ideal.



\- n=2 datasets tested.



\- Marginals depend on proliferation and apoptosis genes surviving upstream filtering. If they've been stripped the wrapper will fall back to uniform.



\- min\_cells drops low-count rows which might hide real but rare populations.



\- min\_link hides Sankey links below the threshold, so a missing ribbon is not a zero.



\- GPU guide is built around a CUDA-enabled Jaxlib which is NVIDIA card exclusive. AMD cards should work via ROCm but is untested here as I do not have an AMD card.



\- This is a notebook, not a package. There is no pip install for my wrapper and no tests. I will also be updating this wrapper when I can and the latest versions will have changes.



# Citation

[![DOI](https://zenodo.org/badge/github/1502328808.svg)](https://doi.org/10.5281/zenodo.25394526)

# Contact

If you have any problems, please open an issue on the GitHub and I will get back to you when possible. Fast response times are not guaranteed.

You can contact me via LinkedIn for anything else: www.linkedin.com/in/john-maguire-76307118a
