# Tuberculosis
This is a repository containing code related to the group project I undertook with Dr. Alba Llibre and Dr. Laura Bravo Merodio

The datasets used in this project is from Branchett, et al., 2026 https://www.nature.com/articles/s41590-026-02544-0#Sec2 

## Structure of this project
For our group project, the goal is, using machine learning, to merge enriched pathways from multiple omic layers in order to get a better understanding of key pathways during TB infection, specifically to compare active TB against latent TB pathways to understand why individuals develop active TB.

My section of the analysis involves using bulk and single-cell RNA seq layers as part of this overall project.

The project is split into two sections:
- bulkRNA
- scRNAseq
Which you can find in their respective folders

## BulkRNA
The first step of this process is to download the dataset for use in DESeq2.
For this, you must run **rna-seq-complete.sh**.
This takes a really long time and a lot of storage, so it deletes the fastq files as it fetches the .sf files to be used for DESeq2.
If you were running this locally, you would have to change:
- The file paths that point towards a local install of nextflow (lines 18 & 19)
- How you load modules into a bash script (lines 13-16)
Otherwise this step uses nf-core fetchngs to retrieve the fastq files then nf-core rnaseq for genome alignment and gene expressions counts. It runs in batches of 10 samples at a time.