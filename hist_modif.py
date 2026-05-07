import numpy as np
from typing import Dict

from hist_utils import ( calculate_hist_of_img, apply_hist_modification_transform)

def perform_hist_modification(img_array: np.ndarray, hist_ref: Dict, mode: str) -> np.ndarray:
    img_flat = img_array.flatten()
    n_pixels = img_flat.size

    hist_input = calculate_hist_of_img(img_array, return_normalized=False)  #υπολογισμός αρχικού ιστογράμματος εισόδου
    sorted_input_keys = np.sort(list(hist_input.keys()))    #ταξινόμηση των διακριτών τιμών φωτεινότητας του ιστογράμματος εισόδου και αναφοράς
    sorted_ref_keys = np.sort(list(hist_ref.keys()))
    mapping = {}    #το λεξικό όπου καταγράφεται ο Μ/Σ κάθε φωτεινότητας σε νέα τιμή

    if mode == "greedy":
        input_idx = 0
        for ref_key in sorted_ref_keys: #για κάθε διακριτή τιμή φωτεινότητας του ιστογράμματος αναφοράς
            target = n_pixels * hist_ref[ref_key]   #επιθυμητό πλήθος pixel σε κάθε στάθμη φωτεινότητας-> N*pref(gi) αντί N/Lg
            current_sum = 0
            while input_idx < len(sorted_input_keys) and current_sum < target:  #γεμίζω κάθε ref_key μέχρι να φτάσω το επιθυμητό πλήθος pixel που αντιστοιχεί στο hist_ref
                pixel_value = sorted_input_keys[input_idx]                      
                mapping[pixel_value] = ref_key  #προσθέτω input_keys στο mapping μέχρι το άθροισμα των counts να φτάσει το target
                current_sum += hist_input[pixel_value]
                input_idx += 1


    elif mode == "non-greedy":
        input_idx = 0
        current_sum = 0
        for ref_key in sorted_ref_keys: #διατρέχω τις φωτεινότητες του ιστογ΄ράμματος εισόδου ταξινομημένες
            if input_idx >= len(sorted_input_keys):
                break
            
            target = n_pixels * hist_ref[ref_key]
            mapping[sorted_input_keys[input_idx]] = ref_key
            current_sum += hist_input[sorted_input_keys[input_idx]]
            input_idx += 1
            
            while input_idx < len(sorted_input_keys) and current_sum < target:
                deficiency = target - current_sum      #έλεγχος αν η επόμενη φωτεινότητα είναι αρκετά μικρή για να ενταχθεί στην τρέχουσα ref_key
                if deficiency < hist_input[sorted_input_keys[input_idx]] / 2:   #αν το υπόλοιπο που απομένει είναι μικρότερο από το μισό του τρέχοντος input_key σταματάω
                    break
                mapping[sorted_input_keys[input_idx]] = ref_key #προχωράω στον επόμενο ref_key
                current_sum += hist_input[sorted_input_keys[input_idx]]
                input_idx += 1
            current_sum = 0


    elif mode == "post-disturbance":
        #προσθέτω τυχαίο θόρυβο
        d = sorted_input_keys[1] - sorted_input_keys[0] if len(sorted_input_keys) > 1 else 1.0  #υπολογίζω την ελάχιστη διαφορά μεταξύ 2 διαδοχικών τιμών φωτεινότητας
        v = np.random.uniform(-d / 2, d / 2, img_array.shape)   #παραγωγή θορύβου από ομοιόμορφη κατανομή
        img_array_hat = np.clip(img_array + v, 0, 1)    #τον προσθέτω στα pixels της εικόνας

        img_flat = img_array_hat.flatten()
        n_pixels = img_flat.size
        hist_hat = calculate_hist_of_img(img_array_hat, return_normalized=False)    #ιστόγραμμα εικόνας img_array_hat
        sorted_hat_keys = np.sort(list(hist_hat.keys()))

        input_idx = 0
        current_sum = 0

        for ref_key in sorted_ref_keys:     #εφαρμογή του greedy αλγορίθμου στην img_array_hat
            target = n_pixels * hist_ref[ref_key]

            while input_idx < len(sorted_hat_keys) and current_sum < target:
                mapping[sorted_hat_keys[input_idx]] = ref_key
                current_sum += hist_hat[sorted_hat_keys[input_idx]]
                input_idx += 1
            
            current_sum = 0

        img_array = img_array_hat  #εφαρμογή του mapping στην img_array_hat εικόνα


    else:
        raise ValueError("Invalid mode. Choose 'greedy', 'non-greedy', or 'post-disturbance'.")

    modified_image = apply_hist_modification_transform(img_array, mapping)  #ο Μ/Σ εφαρμόζεται στην εικόνα
    return modified_image


def perform_hist_eq(
    img_array: np.ndarray,
    mode: str
) -> np.ndarray:
    #υπολογίζω τα unique values της εικόνας
    unique_vals = np.unique(img_array)
    n_unique = len(unique_vals)

    #δημιουργω uniform target ιστόγραμμα με n_unique bins
    uniform_hist = {}
    bins = np.linspace(0, 1, n_unique)
    prob = 1.0 / (n_unique - 1)
    for b in bins[:-1]:
        uniform_hist[b] = prob

    equalized_img = perform_hist_modification(img_array, uniform_hist, mode)
    return equalized_img


def perform_hist_matching(
    img_array: np.ndarray,
    img_array_ref: np.ndarray,
    mode: str
) -> np.ndarray:
    
    hist_ref = calculate_hist_of_img(img_array_ref, return_normalized=True)
    processed_img = perform_hist_modification(img_array, hist_ref, mode)
    
    return processed_img