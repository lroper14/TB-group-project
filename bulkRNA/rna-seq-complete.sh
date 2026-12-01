#!/bin/bash
#SBATCH --job-name=get-sf-files
#SBATCH --account=bravol-tuberculosis
#SBATCH --qos=bbdefault
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=100:0:0
#SBATCH --mail-type END

set -e

# Load the modules
module purge; module load bluebear
module load bear-apps/2025b
module load Java/21.0.8
module load Python/3.13.5-GCCcore-14.3.0

# Direct the script towards the local nextflow install
export NXF_HOME=/rds/projects/b/bravol-tuberculosis/lewis-code/nextflow/home
export NXF_SINGULARITY_CACHEDIR=/rds/projects/b/bravol-tuberculosis/lewis-code/nextflow/singularity_cache


# Define the sf-files filepath
sf_directory="sf-files"

# Delete any rnaseq batches that were going on
rm -rf rnaseq-batches
rm -rf accessions
mkdir accessions
python get-batches.py

# If sf-files directory does not exist then make it
if [ ! -d sf_directory]; then
    mkdir sf-files
fi

# Store the number of accessions made 
num_accessions=$(ls accessions | wc -l)

# For each accession, fetch the fastq files and run nf-core rnaseq
# CHANGE THIS
for i in $(seq 9 $num_accessions)

do
    echo "Batch_status: Starting batch ${i}..."

    nextflow run nf-core/fetchngs \
        -r 1.13.0 \
        -profile bluebear \
        --download_method sratools \
        --input  "accessions/accessions-batch${i}.csv"\
        --outdir "rnaseq-batches/batch${i}/results" \
        --nf_core_pipeline rnaseq \
        -c cleanup.config \
        -work-dir rnaseq-batches/work
        

    nextflow run nf-core/rnaseq \
        --input "rnaseq-batches/batch${i}/results/samplesheet/samplesheet.csv" \
        --outdir "rnaseq-batches/batch${i}/rnaseq-results" \
        -profile bluebear \
        --genome GRCh38 \
        -c cleanup.config \
        -work-dir rnaseq-batches/work

    # Afterwards, find the .sf files and store them in the sf-files directory, it also renames it based on sample names
    find . -name quant.sf -exec sh -c 'for f; do s=$(basename "$(dirname "$f")"); cp "$f" sf-files/"$s".quant.sf; done' sh {} +

    # Remove rnaseq-batches to save space
    rm -rf rnaseq-batches

    echo "Batch_status: Finished batch ${i}"

done