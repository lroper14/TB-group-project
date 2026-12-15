# Tuberculosis
This is a repository containing code related to the group project I undertook with Dr. Alba Llibre and Dr. Laura Bravo Merodio

The datasets used in this project is from Branchett, et al., 2026 https://www.nature.com/articles/s41590-026-02544-0#Sec2 

## Structure of this project
For our group project, the goal is, using machine learning, to merge enriched pathways from multiple omic layers in order to get a better understanding of key pathways during TB infection, specifically to compare active TB against latent TB pathways to understand why individuals develop active TB.

My section of the analysis involves using bulk and single-cell RNA seq layers as part of this overall project.

The project is split into two sections:
- bulkRNA
- scRNAseq

Which you can find in their respective folders, I will list the purpose of each script so hopefully you can navigate it easily.

## BulkRNA
### Branchett-EDA.Rmd
This can be run from start to finish and uses both .csv files in the directory. It provides a table and plots detailing some demographics of the samples.
It also introduces a simple plot showing the means against variances of each genes in each group.

### Differential-expression.Rmd
This uses the limma package to perform a differential gene expression analysis.
It compares each group against IGRAnegative-non-progressors (control group that did not catch *Mtb*) as well as each group against IGRApos non-pregressors (group that caught *Mtb* but did not go on to develop disease, which we would call latent TB)

## scRNAseq
**NOTE:** When running these files the h5ad file takes up a lot of memory (~160GB RAM) so if you were to run these files I recommend you do so on a HPC.

### 01_extract-raw-counts.ipynb
This creates a .h5ad file just containing the raw counts, the gene names and cell barcodes. These raw counts may be used for downstream analysis such as pseudobulk analysis.

### log1p-analysis.ipynb
This just analyses the log1p normalised data