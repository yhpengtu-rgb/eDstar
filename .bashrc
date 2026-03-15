# some more ls aliases
alias ll='ls -alF'
alias la='ls -A'
alias l='ls -CF'

# default file mode 0666
umask 0000

PS1="\w> "

export PATH=$PATH:/cpfs01/projects-HDD/cfff-6f3a36a0cd1e_HDD/tupeng/miniconda3/bin
UNZIP_DISABLE_ZIPBOMB_DETECTION=TRUE
export UNZIP_DISABLE_ZIPBOMB_DETECTION
export CUTLASS_PATH=/cpfs01/projects-HDD/cfff-6f3a36a0cd1e_HDD/tupeng/projects/cutlass
export PATH="/cpfs01/projects-HDD/cfff-6f3a36a0cd1e_HDD/tupeng/projects/protenix/localcolabfold/colabfold-conda/bin:$PATH"
export "PATH=/cpfs01/projects-HDD/cfff-6f3a36a0cd1e_HDD/tupeng/workdir/MMseqs2/build/bin/:$PATH"
export PYTHONPATH=$PYTHONPATH:ColabFold
