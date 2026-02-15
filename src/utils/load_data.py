import numpy as np 
import random
import torch 
from datasets import load_dataset

def set_seed(seed):
    np.random.seed(seed)
    torch.random.manual_seed(seed)


import itertools
import numpy as np
import torch
from datasets import load_dataset

def get_data(
    tokenizer,
    nsamples: int = 50,
    seqlen: int = 2048,
    device=None,
    seed: int = 0,
    sample_size: int = 500,
    shuffle_buffer: int = 3_000
):
    # 1) stream the train split (no full download)
    # Other example datasets:
    # - togethercomputer/RedPajama-Data-1T-Sample
    # - monology/pile-uncopyrighted
    # - wikitext
    ds = load_dataset(
        "togethercomputer/RedPajama-Data-1T",
        name="default",
        split="train",
        streaming=True,
        trust_remote_code=True
    )

    # 2) shuffle in a sliding buffer, then take only `sample_size`
    ds_shuf = ds.shuffle(buffer_size=shuffle_buffer, seed=seed)
    texts = []
    print(f"Loading and shuffling data with buffer size {shuffle_buffer}...")
    for t in itertools.islice(ds_shuf, sample_size):
        texts.append(t["text"])
        print(f"Loaded {len(texts)} samples", end="\r")
    print()

    # 3) tokenize & chunk
    enc = tokenizer(
        "\n\n".join(texts),
        return_tensors="pt",
        add_special_tokens=False
    ).input_ids

    seqs = []
    for i in range(nsamples):
        chunk = enc[:, i*seqlen:(i+1)*seqlen].to(device)
        seqs.append(chunk.reshape(1, seqlen))

    return seqs



def get_wikitext(tokenizer, seqlen=2048, device=None):
    testdata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')
    testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt', add_special_tokens=False)
    testenc = testenc.input_ids

    testseq_list = []
    nsamples = testenc.numel() // seqlen

    for i in range(nsamples):
        testenc_cur = testenc[:,(i * seqlen):((i+1) * seqlen)].to(device)
        testseq_list.append(testenc_cur.reshape(1, seqlen))
    return testseq_list

def get_pg19(tokenizer, seqlen=2048, device=None):
    valdata = load_dataset(
        'emozilla/pg19', split='validation'
    )

    testseq_list = []
    valenc = tokenizer(' '.join(valdata[:5]['text']), return_tensors='pt').input_ids 
    for i in range(100):
        testseq_list.append(valenc[:, (i * seqlen):((i+1) * seqlen)].to(device))
    return testseq_list

def get_c4(tokenizer, seqlen=2048, device=None):
    valdata = load_dataset("NeelNanda/c4-10k")

    testseq_list = []
    valenc = tokenizer(' '.join(valdata["train"][:5000]['text']), return_tensors='pt').input_ids
    for i in range(100):
        testseq_list.append(valenc[:, (i * seqlen):((i+1) * seqlen)].to(device))
    return testseq_list

def get_test_data(dataset_name, tokenizer=None, seed=0, seqlen=2048, device=None):
    random.seed(seed)
    set_seed(seed)
    if dataset_name == "wikitext":
        return get_wikitext(tokenizer, seqlen=seqlen, device=device)
    elif dataset_name == "c4":
        return get_c4(tokenizer, seqlen=seqlen, device=device)
    elif dataset_name == "pg19":
        return get_pg19(tokenizer, seqlen=seqlen, device=device)
