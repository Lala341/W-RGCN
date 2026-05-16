#!/bin/bash
#SBATCH --nodes=1
#SBATCH --time=23:00:00
#SBATCH -p gpua100
#SBATCH --gres=gpu:1
#SBATCH --mem=300G
#SBATCH --export=none
#SBATCH --job-name=hub1
#SBATCH --output=outputJob_build_ontologies.txt



# Your commands to run on the cluster go below this line
echo "Start Loading modules"
module load anaconda3/2024.06/gcc-13.2.0

# Navigate to your project directory
cd /gpfs/users/forerocl/phd_thesis/PhD_OntoKG
# Optional: Create a virtual environment (only needed once)
#conda create -n myenv python=3.10 -y
# Activate conda environment
source activate myenv

#conda install -y pip
#conda install -y matplotlib
#conda install -y numpy
#conda update matplotlib
# Install dependencies
python -m pip install -r requirements.txt --quiet --disable-pip-version-check --no-input

# Run your Python script

python buildontology.py --datasets GSE54514 --filter deg --model_type simplify_base --version v2.14





python buildontology.py --datasets GSE54514 --filter deg --overlappingpercentage 0.2 --numberofgroups 2 --version v2.10 && python buildontology.py --datasets GSE54514 --filter deg --overlappingpercentage 0.2 --numberofgroups 3 --version v2.10  && python buildontology.py --datasets GSE54514 --filter deg --overlappingpercentage 0.2 --numberofgroups 4 --version v2.10 && python buildontology.py --datasets GSE54514 --filter deg --overlappingpercentage 0.2 --numberofgroups 5 --version v2.10


python buildontology.py --datasets GSE76293 --filter deg --overlappingpercentage 0.2 --numberofgroups 2 --version v2.10 && python buildontology.py --datasets GSE76293 --filter deg --overlappingpercentage 0.2 --numberofgroups 3 --version v2.10  && python buildontology.py --datasets GSE76293 --filter deg --overlappingpercentage 0.2 --numberofgroups 4 --version v2.10 && 


python buildontology.py --datasets GSE76293 --filter deg --overlappingpercentage 0.2 --numberofgroups 5 --version v2.10 && 



python buildontology.py --datasets GSE54514 --filter deg --overlappingpercentage 0.2 --numberofgroups 4 --version v2.12



python buildontology.py --datasets GSE40012 --filter deg --overlappingpercentage 0.2 --numberofgroups 2 --version v2.10 && 
python buildontology.py --datasets GSE40012 --filter deg --overlappingpercentage 0.2 --numberofgroups 3 --version v2.10  && 

python buildontology.py --datasets GSE40012 --filter deg --overlappingpercentage 0.2 --numberofgroups 4 --version v2.10 && 
python buildontology.py --datasets GSE40012 --filter deg --overlappingpercentage 0.2 --numberofgroups 5 --version v2.10

#python buildontology.py --datasets GSE54514 --filter var
#python buildontology.py --datasets GSE54514 --filter no


python buildontology.py --datasets GSE76293 --filter deg --overlappingpercentage 0.2 --numberofgroups 2 --version v2.10

python buildontology.py --datasets GSE40012 --filter deg --overlappingpercentage 0.2 --numberofgroups 2 --version v2.10

#python clusteringexpression.py --datasets GSE54514 --filter deg && python clusteringexpression.py --datasets GSE76293 --filter deg && python clusteringexpression.py --datasets GSE40012 --filter deg

#python buildontology.py --datasets GSE65682 --filter deg
#python buildontology.py --datasets GSE65682 --filter var
#python buildontology.py --datasets GSE65682 --filter no

#python buildontology.py --datasets GSE76293 --filter deg
#python buildontology.py --datasets GSE76293 --filter var
#python buildontology.py --datasets GSE76293 --filter no

#python buildontology.py --datasets GSE40012 --filter deg
#python buildontology.py --datasets GSE40012 --filter var
#python buildontology.py --datasets GSE40012 --filter no
#python clusteringexpression.py --datasets GSE54514 --filter deg

 