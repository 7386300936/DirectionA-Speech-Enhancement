
import time

import csv

import torch as th

import numpy as np

import scipy.io.wavfile as wav

from itertools import permutations

from model_SC_CHM_Fusion import MS_SL2_split_model

from conf import nnet_conf



MAX_INT16 = np.iinfo(np.int16).max



def read_scp(path):

    data = {}

    with open(path, "r") as f:

        for line in f:

            key, wav_path = line.strip().split(maxsplit=1)

            data[key] = wav_path

    return data



def read_wav(path):

    sr, x = wav.read(path)

    x = x.astype(np.float32) / MAX_INT16

    if x.ndim > 1:

        x = x[:, 0]

    return sr, x



def sisnr(x, s, eps=1e-8):

    x = x - np.mean(x)

    s = s - np.mean(s)

    target = np.sum(x * s) * s / (np.sum(s ** 2) + eps)

    noise = x - target

    return 20 * np.log10((np.linalg.norm(target) + eps) / (np.linalg.norm(noise) + eps))



def best_perm_sisnr(est_list, ref_list):

    best = -1e9

    for p in permutations(range(len(ref_list))):

        val = 0.0

        for i, j in enumerate(p):

            val += sisnr(est_list[i], ref_list[j])

        val /= len(ref_list)

        best = max(best, val)

    return best



device = th.device("cuda" if th.cuda.is_available() else "cpu")

print("device:", device)



model = MS_SL2_split_model(**nnet_conf).to(device)

ckpt_path = "Gpt_version/checkpoint_directionA_40_30epochs/best.pt.tar"

ckpt = th.load(ckpt_path, map_location=device)



if "model_state_dict" in ckpt:

    model.load_state_dict(ckpt["model_state_dict"], strict=False)

else:

    model.load_state_dict(ckpt, strict=False)



model.eval()

print("Loaded checkpoint:", ckpt_path)



mix_scp = read_scp("final_dataset/tt/mix.scp")

spk1_scp = read_scp("final_dataset/tt/spk1.scp")

spk2_scp = read_scp("final_dataset/tt/spk2.scp")



keys = list(mix_scp.keys())

print("Total test files:", len(keys))



csv_path = "Gpt_version/directionA_full_test_results.csv"

sisnr_before_list = []

sisnr_after_list = []

sisnri_list = []

time_list = []



start_all = time.time()



with open(csv_path, "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow(["index", "key", "sisnr_before_db", "sisnr_after_db", "sisnri_db", "inference_time_sec"])



    for idx, key in enumerate(keys, 1):

        sr, mix = read_wav(mix_scp[key])

        _, s1 = read_wav(spk1_scp[key])

        _, s2 = read_wav(spk2_scp[key])



        min_len = min(len(mix), len(s1), len(s2))

        mix = mix[:min_len]

        s1 = s1[:min_len]

        s2 = s2[:min_len]



        x = th.from_numpy(mix).float().unsqueeze(0).to(device)



        if device.type == "cuda":

            th.cuda.synchronize()

        t0 = time.time()



        with th.no_grad():

            est = model(x)



        if device.type == "cuda":

            th.cuda.synchronize()

        infer_time = time.time() - t0



        e1 = est[0].detach().cpu().numpy().reshape(-1)[:min_len]

        e2 = est[1].detach().cpu().numpy().reshape(-1)[:min_len]



        before = best_perm_sisnr([mix, mix], [s1, s2])

        after = best_perm_sisnr([e1, e2], [s1, s2])

        improvement = after - before



        sisnr_before_list.append(before)

        sisnr_after_list.append(after)

        sisnri_list.append(improvement)

        time_list.append(infer_time)



        writer.writerow([idx, key, before, after, improvement, infer_time])



        if idx % 50 == 0 or idx == len(keys):

            print(f"{idx}/{len(keys)} | Avg SI-SNRi: {np.mean(sisnri_list):.4f} dB | Avg time: {np.mean(time_list):.4f}s")



total_time = time.time() - start_all



print("===================================")

print(f"Average SI-SNR before: {np.mean(sisnr_before_list):.4f} dB")

print(f"Average SI-SNR after : {np.mean(sisnr_after_list):.4f} dB")

print(f"Average SI-SNRi      : {np.mean(sisnri_list):.4f} dB")

print(f"Average inference time per file: {np.mean(time_list):.4f} sec")

print(f"Total evaluation time: {total_time/60:.2f} min")

print("Saved CSV:", csv_path)

print("✅ Full evaluation finished")

