import csv

accessions = []

with open("original-accessions.csv", "r") as file:
    reader = csv.reader(file)

    for row in reader:
        accessions.append(row[0])
accessions_per_file = 10
batch_number = 1
temp_accessions = []

for accession in accessions:
    # Add each accession to a list
    temp_accessions.append(accession)

    if len(temp_accessions) == accessions_per_file:
        with open(f'./accessions/accessions-batch{batch_number}.csv', 'w') as file:
            file.writelines(item + '\n' for item in temp_accessions)
        temp_accessions = []
        batch_number += 1

with open(f'./accessions/accessions-batch{batch_number}.csv', 'w') as file:
    file.writelines(item + '\n' for item in temp_accessions)

