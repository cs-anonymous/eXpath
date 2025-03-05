
# mkdir -p out/KEX/complex_FB15k
# python KEX.py --dataset FB15k --model complex 

# mkdir -p out/KEX/conve_FB15k
# python KEX.py --dataset FB15k --model conve 

for model in complex conve transe; do
    for dataset in FB15k WN18 FB15k-237 WN18RR; do
        mkdir -p out/KEX/${model}_${dataset}
        python KEX.py --dataset ${dataset} --model ${model}
        cp input_facts/${filename} out/KEX/${model}_${dataset}/target.txt
    done
done

