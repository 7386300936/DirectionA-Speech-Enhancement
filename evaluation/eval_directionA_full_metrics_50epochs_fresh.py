
import time

import csv

import torch as th

import numpy as np

import scipy.io.wavfile as wav

from itertools import permutations

from pesq import pesq

from pystoi import stoi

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



def best_perm_by_sisnr(est_list, ref_list):

    best_score = -1e9

    best_perm = None

    for p in permutations(range(len(ref_list))):

        val = 0.0

        for i, j in enumerate(p):

            val += sisnr(est_list[i], ref_list[j])

        val /= len(ref_list)

        if val > best_score:

            best_score = val

            best_perm = p

    return best_perm, best_score



def safe_pesq(sr, clean, enhanced):

    try:

        return pesq(sr, clean, enhanced, "wb")

    except Exception:

        return np.nan



def safe_stoi(sr, clean, enhanced):

    try:

        return stoi(clean, enhanced, sr, extended=False)

    except Exception:

        return np.nan



device = th.device("cuda" if th.cuda.is_available() else "cpu")

print("device:", device)



model = MS_SL2_split_model(**nnet_conf).to(device)

ckpt_path = "Gpt_version/checkpoint_directionA_40_50epochs_fresh/best.pt.tar"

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



csv_path = "Gpt_version/directionA_full_metrics_50epochs_fresh_results.csv"



sisnr_before_list = []

sisnr_after_list = []

sisnri_list = []

pesq_before_list = []

pesq_after_list = []

pesqi_list = []

stoi_before_list = []

stoi_after_list = []

stoii_list = []

time_list = []



start_all = time.time()



with open(csv_path, "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([

        "index", "key",

        "sisnr_before_db", "sisnr_after_db", "sisnri_db",

        "pesq_before", "pesq_after", "pesq_improvement",

        "stoi_before", "stoi_after", "stoi_improvement",

        "inference_time_sec"

    ])



    for idx, key in enumerate(keys, 1):

        sr, mix = read_wav(mix_scp[key])

        _, s1 = read_wav(spk1_scp[key])

        _, s2 = read_wav(spk2_scp[key])



        min_len = min(len(mix), len(s1), len(s2))

        mix = mix[:min_len]

        s1 = s1[:min_len]

        s2 = s2[:min_len]

        refs = [s1, s2]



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

        ests = [e1, e2]



        before_perm, before_sisnr = best_perm_by_sisnr([mix, mix], refs)

        after_perm, after_sisnr = best_perm_by_sisnr(ests, refs)

        sisnri = after_sisnr - before_sisnr



        before_pesq_vals = []

        after_pesq_vals = []

        before_stoi_vals = []

        after_stoi_vals = []



        for est_i, ref_j in enumerate(after_perm):

            clean = refs[ref_j]

            enh = ests[est_i]

            noisy = mix



            before_pesq_vals.append(safe_pesq(sr, clean, noisy))

            after_pesq_vals.append(safe_pesq(sr, clean, enh))



            before_stoi_vals.append(safe_stoi(sr, clean, noisy))

            after_stoi_vals.append(safe_stoi(sr, clean, enh))



        pesq_before = float(np.nanmean(before_pesq_vals))

        pesq_after = float(np.nanmean(after_pesq_vals))

        pesqi = pesq_after - pesq_before



        stoi_before = float(np.nanmean(before_stoi_vals))

        stoi_after = float(np.nanmean(after_stoi_vals))

        stoii = stoi_after - stoi_before



        sisnr_before_list.append(before_sisnr)

        sisnr_after_list.append(after_sisnr)

        sisnri_list.append(sisnri)

        pesq_before_list.append(pesq_before)

        pesq_after_list.append(pesq_after)

        pesqi_list.append(pesqi)

        stoi_before_list.append(stoi_before)

        stoi_after_list.append(stoi_after)

        stoii_list.append(stoii)

        time_list.append(infer_time)



        writer.writerow([

            idx, key,

            before_sisnr, after_sisnr, sisnri,

            pesq_before, pesq_after, pesqi,

            stoi_before, stoi_after, stoii,

            infer_time

        ])



        if idx % 50 == 0 or idx == len(keys):

            print(

                f"{idx}/{len(keys)} | "

                f"SI-SNRi: {np.nanmean(sisnri_list):.4f} dB | "

                f"PESQ: {np.nanmean(pesq_after_list):.4f} | "

                f"STOI: {np.nanmean(stoi_after_list):.4f} | "

                f"Time: {np.nanmean(time_list):.4f}s"

            )



total_time = time.time() - start_all



print("===================================")

print(f"Average SI-SNR before: {np.nanmean(sisnr_before_list):.4f} dB")

print(f"Average SI-SNR after : {np.nanmean(sisnr_after_list):.4f} dB")

print(f"Average SI-SNRi      : {np.nanmean(sisnri_list):.4f} dB")

print(f"Average PESQ before  : {np.nanmean(pesq_before_list):.4f}")

print(f"Average PESQ after   : {np.nanmean(pesq_after_list):.4f}")

print(f"Average PESQ improve : {np.nanmean(pesqi_list):.4f}")

print(f"Average STOI before  : {np.nanmean(stoi_before_list):.4f}")

print(f"Average STOI after   : {np.nanmean(stoi_after_list):.4f}")

print(f"Average STOI improve : {np.nanmean(stoii_list):.4f}")

print(f"Average inference time per file: {np.nanmean(time_list):.4f} sec")

print(f"Total evaluation time: {total_time/60:.2f} min")

print("Saved CSV:", csv_path)

print("✅ Full SI-SNRi + PESQ + STOI evaluation finished")

