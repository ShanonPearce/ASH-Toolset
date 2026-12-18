# -*- coding: utf-8 -*-
"""
Created on Fri Aug 18 23:20:14 2023

@author: Shanon
"""


# import packages
import numpy as np
from os.path import join as pjoin
from pathlib import Path
import time
import logging
from ash_toolset import helper_functions as hf
from ash_toolset import constants as CN
import shutil
import os
from SOFASonix import SOFAFile
from datetime import datetime
import glob
logger = logging.getLogger(__name__)
log_info=1

# get the start time
st = time.time()


def export_brir(brir_arr,  brir_name, primary_path, hesuvi_path=None, brir_dir_export=True, brir_ts_export=True, hesuvi_export=True, gui_logger=None, multichan_export=False, resample_mode=CN.RESAMPLE_MODE_LIST[0],
                 spatial_res=1, sofa_export=False, reduce_dataset=False, brir_meta_dict={}, sofa_conv=None, use_stored_brirs=False, brir_dict_list=[], sofa_spatial_res=None):
    """
    Function to export a customised BRIR to WAV files
    :param brir_arr: numpy array, containing set of BRIRs. 4d array. d1 = elevations, d2 = azimuths, d3 = channels, d4 = samples
    :param acoustic_space: str, shorthand name of selected acoustic space
    :param brir_name: string, name of brir
    :param primary_path: string, base path to save files to
    :param brir_dir_export: int, 1 = export directional wav brirs
    :param brir_ts_export: int, 1 = export true stereo wav brirs
    :param hesuvi_export: int, 1 = export hesuvi compatible wav brirs
    :param direct_gain_db: float, adjust gain of direct sound in dB
    :param gui_logger: gui logger object for dearpygui
    :param spatial_res: processing resolution index; MHR is SOFA-only and must be passed as sofa_spatial_res
    :param samp_freq: int, sample frequency in Hz
    :param brir_meta_dict: dict, contains inputs relating to channel directions
    :return: None
    """ 
    
    # 2026-12-18: Keep MHR out of processing and pass it only as a SOFA layout.
    if spatial_res == CN.SPATIAL_RES_MHR_INDEX:
        raise ValueError("MHR is SOFA-only; use High processing and pass MHR as sofa_spatial_res.")
    
    # get the start time
    st = time.time()
    brir_data =[]
    try:
        
        log_string = 'Preparing BRIRs for export'
        hf.log_with_timestamp(log_string, gui_logger) 
        
        
    
        if use_stored_brirs == False:#standard mode
            if not isinstance(brir_arr, np.ndarray) or brir_arr.ndim != 4:
                raise ValueError("brir_arr must be a 4D NumPy array [elev, azim, channels, samples]")
            total_samples_brir = len(brir_arr[0][0][0])    
            #gain adjustment
            max_amp = np.max(np.abs(brir_arr))
        else:
            if not brir_dict_list:
                raise ValueError("brir_dict_list is empty — expected at least one stored BRIR entry when use_stored_brirs=True.")
            sample_dict = brir_dict_list[0]
            sample_brir=sample_dict["out_wav_array"]
            total_samples_brir = len(sample_brir)    
            max_amp=1#already adjusted gain
  
        #hesuvi path
        if hesuvi_path is None:
            if 'EqualizerAPO' in primary_path:
                hesuvi_path = pjoin(primary_path,'HeSuVi')#stored outside of project folder (within hesuvi installation)
            else:
                hesuvi_path = pjoin(primary_path, CN.PROJECT_FOLDER,'HeSuVi')#stored within project folder
    
        #get relevant information from dict
        if brir_meta_dict:
            direct_gain_db = brir_meta_dict.get("direct_gain_db")
            samp_freq = brir_meta_dict.get("samp_freq_int")
            bit_depth = brir_meta_dict.get("bit_depth")
  
        else:
            raise ValueError('brir_meta_dict not populated')
  
        #reduce gain if direct gain db is less than max value, results in more consistent gains when direct gain varies
        reduction_gain_db = (CN.DIRECT_GAIN_MAX-direct_gain_db)*-1/2
        reduction_gain = hf.db2mag(reduction_gain_db)
        
        #output array length = input array length due to being already cropped
        out_wav_samples_44 = total_samples_brir
        #also calculate for 48kHz
        out_wav_samples_48 = round(out_wav_samples_44 * float(48000) / 44100) 
            
        if spatial_res >= 0 and spatial_res < CN.NUM_SPATIAL_RES:
            elev_min=CN.SPATIAL_RES_ELEV_MIN_IN[spatial_res] 
            elev_max=CN.SPATIAL_RES_ELEV_MAX_IN[spatial_res] 
            elev_nearest=CN.SPATIAL_RES_ELEV_NEAREST_IN[spatial_res] #as per hrir dataset
            azim_nearest=CN.SPATIAL_RES_AZIM_NEAREST_IN[spatial_res] 
            total_azim_brir = int(360/azim_nearest)#should be identical to above lengths
            total_elev_brir = int((elev_max-elev_min)/elev_nearest +1)#should be identical to above lengths
        else:
            raise ValueError('Invalid spatial resolution')
        
        #
        ## write set of directional WAVs
        #
   
        out_wav_array=np.zeros((out_wav_samples_44,2))
 
        #output directory - wav files
        brir_folder = brir_name
        out_file_dir_wav = pjoin(primary_path, CN.PROJECT_FOLDER_BRIRS,brir_folder)
        
        #directional BRIRs, one wav per direction
        if brir_dir_export == True:
            Path(out_file_dir_wav).mkdir(exist_ok=True, parents=True)#never need to call mkdir inside the loop
            if not hf.check_write_permissions(out_file_dir_wav, gui_logger):
                # Skip exporting or raise exception
                return brir_data
            
            if reduce_dataset == True:
                #case for reduced dataset, only output selected directions and some common directions
                direction_matrix_out = generate_direction_matrix(spatial_res=spatial_res, variant=3, brir_meta_dict=brir_meta_dict)
            else:
                #regular case
                direction_matrix_out = generate_direction_matrix(spatial_res=spatial_res, variant=2)
            #also a matrix for storing select brirs
            direction_matrix_store = generate_direction_matrix(spatial_res=spatial_res, variant=1)
            
            #full brir dataset not provided, using dictionary list (previous output stored in memory)
            if use_stored_brirs == True:
                for elev in range(total_elev_brir):
                    elev_deg = int(elev_min + elev*elev_nearest)
                    elev_deg_wav=elev_deg
                    for azim in range(total_azim_brir):
                        azim_deg = int(azim*azim_nearest)
                        azim_deg_wav = int(0-azim_deg) if azim_deg < 180 else int(360-azim_deg)
                        if direction_matrix_out[elev][azim][0][0] == 1:  
                            
                            for data_dict in brir_dict_list:
                                elev_deg_dict = data_dict["elev_deg_wav"]
                                azim_deg_dict = data_dict["azim_deg_wav"]
                                
                                if elev_deg_dict == elev_deg_wav and azim_deg_dict == azim_deg_wav:#matching direction found
                                    out_wav_array = data_dict["out_wav_array"]
                                    #write wav
                                    out_file_name = 'BRIR' + '_E' + str(elev_deg_wav) + '_A' + str(azim_deg_wav) + '.wav'
                                    
                                    out_file_path = pjoin(out_file_dir_wav,out_file_name)
   
                                    #resample if samp_freq is not 44100
                                    if samp_freq != CN.SAMP_FREQ:
                                        out_wav_resampled = hf.resample_signal(out_wav_array, new_rate=samp_freq,mode=resample_mode)
                                        hf.write2wav(file_name=out_file_path, data=out_wav_resampled, bit_depth=bit_depth, samplerate=samp_freq)
                                    else:
                                        hf.write2wav(file_name=out_file_path, data=out_wav_array, bit_depth=bit_depth, samplerate=samp_freq)
            #normal process, use full dataset
            else:
       
                # removal of old files
                if reduce_dataset:
                    if os.path.exists(out_file_dir_wav):
                        files = glob.glob(pjoin(out_file_dir_wav, '*'))  # get all files in directory
                        deleted = 0
                        failed = 0
                        for f in files:
                            try:
                                os.remove(f)
                                deleted += 1
                            except Exception as e:
                                failed += 1
                                hf.log_with_timestamp(
                                    f"Warning: Could not delete file '{f}': {e}",
                                    gui_logger=None,
                                    log_type=1,
                                    exception=e
                                )
                        # summary log
                        hf.log_with_timestamp(
                            f"Cleared directory: {out_file_dir_wav} "
                            f"(deleted={deleted}, failed={failed})",
                            gui_logger=None
                        )
                    else:
                        os.makedirs(out_file_dir_wav)

                #write stereo wav for each elev and az
                for elev in range(total_elev_brir):
                    elev_deg = int(elev_min + elev*elev_nearest)
                    elev_deg_wav=elev_deg
                    for azim in range(total_azim_brir):
                        azim_deg = int(azim*azim_nearest)
                        azim_deg_wav = int(0-azim_deg) if azim_deg < 180 else int(360-azim_deg)
                        
                        if direction_matrix_out[elev][azim][0][0] == 1 or direction_matrix_store[elev][azim][0][0] == 1: 
           
                            brir_chunk = brir_arr[elev][azim]
                            if brir_chunk.shape[0] != 2:
                                raise ValueError(f"Expected 2 channels, got {brir_chunk.shape[0]} at elev {elev}, azim {azim}")
                            
                            samples_to_use = min(out_wav_samples_44, brir_chunk.shape[1])
                            #out_wav_array[:] = 0  # clear
                            out_wav_array = np.zeros((out_wav_samples_44, 2), dtype=brir_arr.dtype)
                            out_wav_array[:samples_to_use, :] = brir_chunk[:, :samples_to_use].T * (reduction_gain/max_amp)
                            
                            
                        if direction_matrix_store[elev][azim][0][0] == 1 and brir_name == CN.FOLDER_BRIRS_LIVE: 
                            # Create a dictionary with the required variables
                            data_dict = {
                                "elev_deg_wav": elev_deg_wav,
                                "azim_deg_wav": azim_deg_wav,
                                "out_wav_array": np.copy(out_wav_array) # Keep as NumPy array if suitable, before resampling
                            }
        
                            # Append the dictionary to the list for later use
                            brir_data.append(data_dict)
                            
                        if direction_matrix_out[elev][azim][0][0] == 1:  
                            #write wav
                            out_file_name = 'BRIR' + '_E' + str(elev_deg_wav) + '_A' + str(azim_deg_wav) + '.wav'
                            
                            out_file_path = pjoin(out_file_dir_wav,out_file_name)
       
                            #resample if samp_freq is not 44100
                            if samp_freq != CN.SAMP_FREQ:
                                out_wav_resampled = hf.resample_signal(out_wav_array, new_rate=samp_freq,mode=resample_mode)
                                hf.write2wav(file_name=out_file_path, data=out_wav_resampled, bit_depth=bit_depth, samplerate=samp_freq)
                            else:
                                hf.write2wav(file_name=out_file_path, data=out_wav_array, bit_depth=bit_depth, samplerate=samp_freq)
                            
  
            #finished
            log_string = 'BRIR WAV set saved to: ' + str(out_file_dir_wav)
            hf.log_with_timestamp(log_string, gui_logger) 
  
   
        #
        ## write set of HESUVI WAVs or True stereo WAVs or 16 Channel WAVs
        #
        
        if use_stored_brirs == False:
  
          
                        
            if (brir_ts_export or hesuvi_export or multichan_export):
    
               # Validate spatial resolution
               if 0 <= spatial_res < CN.NUM_SPATIAL_RES:
                   elev_min = CN.SPATIAL_RES_ELEV_MIN_IN[spatial_res]
                   elev_nearest = CN.SPATIAL_RES_ELEV_NEAREST_IN[spatial_res]
                   azim_nearest = CN.SPATIAL_RES_AZIM_NEAREST_IN[spatial_res]
               else:
                   raise ValueError('Invalid spatial resolution')
       
               # Output directories
               out_file_dir_wav_44 = pjoin(hesuvi_path, 'hrir', '44')
               out_file_dir_wav_48 = pjoin(hesuvi_path, 'hrir')
       
               # Base sources
               SOURCES_DICT = [
                    {"name": "FC", "dict_keys": ("fde_elev_c", "fde_azim_c"), "gain_key": "fde_gain_c", "default_az": 0,   "he_channels": (6, 13)},
                    {"name": "FL", "dict_keys": ("fde_elev_fl", "fde_azim_fl"), "gain_key": "fde_gain_fl", "default_az": 30,  "he_channels": (0, 1), "ts_channels": (0, 1)},
                    {"name": "FR", "dict_keys": ("fde_elev_fr", "fde_azim_fr"), "gain_key": "fde_gain_fr", "default_az": 330, "he_channels": (8, 7), "ts_channels": (2, 3)},
                    {"name": "SL", "dict_keys": ("fde_elev_sl", "fde_azim_sl"), "gain_key": "fde_gain_sl", "default_az": 90,  "he_channels": (2, 3)},
                    {"name": "SR", "dict_keys": ("fde_elev_sr", "fde_azim_sr"), "gain_key": "fde_gain_sr", "default_az": 270, "he_channels": (10, 9)},
                    {"name": "BL", "dict_keys": ("fde_elev_rl", "fde_azim_rl"), "gain_key": "fde_gain_rl", "default_az": 135, "he_channels": (4, 5)},
                    {"name": "BR", "dict_keys": ("fde_elev_rr", "fde_azim_rr"), "gain_key": "fde_gain_rr", "default_az": 225, "he_channels": (12, 11)},
                ]
       
               # Initialize arrays (44.1 kHz buffers only; 48k will be produced at final write-time)
               brir_out_16ch   = np.zeros((CN.NUM_OUT_CHANNELS_MC, out_wav_samples_44))
               brir_out_44_he  = np.zeros((CN.NUM_OUT_CHANNELS_HE, out_wav_samples_44))
               brir_out_48_he  = np.zeros((CN.NUM_OUT_CHANNELS_HE, out_wav_samples_48))  # keep shape for later use, but don't fill now
               brir_out_44_ts  = np.zeros((CN.NUM_OUT_CHANNELS_TS, out_wav_samples_44))
  
               # --- Dynamic 16-channel mapping ---
               multichan_mapping=brir_meta_dict.get("multichan_mapping", CN.PRESET_16CH_LABELS[0])
               # Remove everything after the first space (i.e. drop " - description")
               multichan_mapping_clean = multichan_mapping.split(" ", 1)[0].strip()
               # Split into channel order
               mapping_order = multichan_mapping_clean.split("|")
               # e.g. ['FL', 'FR', 'FC', 'LFE', 'SL', 'SR', 'BL', 'BR']
       
               # Identify LFE channels safely
               lfe_channels = None
               if "LFE" in mapping_order:
                   lfe_idx = mapping_order.index("LFE")
                   lfe_channels = (lfe_idx * 2, lfe_idx * 2 + 1)
       
               # Assign 16-channel indices dynamically for sources present
               for src in SOURCES_DICT:
                   if src["name"] in mapping_order:
                       idx = mapping_order.index(src["name"])
                       src["ch16"] = (idx * 2, idx * 2 + 1)
       
               # --- Loop over sources ---
               for src in SOURCES_DICT:
       
                   # Elevation and azimuth from GUI dict or defaults
                   if brir_meta_dict:
                       selected_elev = int(brir_meta_dict.get(src["dict_keys"][0], 0))
                       selected_az   = int(brir_meta_dict.get(src["dict_keys"][1], 0))
                       dezired_az = 0 - selected_az if selected_az <= 0 else 360 - selected_az
                   else:
                       selected_elev = 0
                       dezired_az = src["default_az"]
                   # Gain handling (dB → magnitude)
                   if brir_meta_dict and "gain_key" in src:
                       gain_db = float(brir_meta_dict.get(src["gain_key"], 0.0))
                   else:
                       gain_db = 0.0
                   gain_mag = hf.db2mag(gain_db)
              
       
                   # Convert to array indices
                   elev_id = int((selected_elev - elev_min) / elev_nearest)
                   azim_id = int(dezired_az / azim_nearest)
       
                   # Defensive index checks (clamp to valid range)
                   elev_id = max(0, min(elev_id, total_elev_brir - 1))
                   azim_id = max(0, min(azim_id, total_azim_brir - 1))
       
                   # Load BRIR into zero-padded array (operate at 44.1k native length only)
                   data_pad = np.zeros((out_wav_samples_44, 2))
                   brir_chan = brir_arr[elev_id][azim_id]  # expected shape (2, samples)
                   available_samples = brir_chan.shape[1]
       
                   samples_to_copy = min(out_wav_samples_44, available_samples)
                   if samples_to_copy > 0:
                       scale = gain_mag * reduction_gain / max_amp
                       data_pad[:samples_to_copy, 0] = brir_chan[0, :samples_to_copy] * scale
                       data_pad[:samples_to_copy, 1] = brir_chan[1, :samples_to_copy] * scale
       
                   # NOTE: Do NOT resample here. Resampling to 48k will be done once at final write time,
                   # mirroring the behavior of the other export branches.
       
                   # Assign to HESUVI channels (44.1k buffer)
                   ch_left, ch_right = src["he_channels"]
                   brir_out_44_he[ch_left, :] = data_pad[:, 0]
                   brir_out_44_he[ch_right, :] = data_pad[:, 1]
       
                   # Assign to True Stereo if defined
                   if "ts_channels" in src:
                       ts_left, ts_right = src["ts_channels"]
                       brir_out_44_ts[ts_left, :] = data_pad[:, 0]
                       brir_out_44_ts[ts_right, :] = data_pad[:, 1]
       
                   # Assign to 16-channel array dynamically
                   if "ch16" in src:
                       ch16_left, ch16_right = src["ch16"]
                       brir_out_16ch[ch16_left, :] = data_pad[:, 0]
                       brir_out_16ch[ch16_right, :] = data_pad[:, 1]
       
                   # Copy FC data to LFE channels if both exist
                   if lfe_channels and src["name"] == "FC":
                       brir_out_16ch[lfe_channels[0], :] = data_pad[:, 0]
                       brir_out_16ch[lfe_channels[1], :] = data_pad[:, 1]    
    
                
                
            if brir_ts_export == True:
                #
                #true stereo
                #
                output_wav_ts = brir_out_44_ts
                output_wav_ts = output_wav_ts.transpose()
                out_file_name = 'BRIR_True_Stereo.wav'
                
                out_file_path = pjoin(out_file_dir_wav,out_file_name)
                if not hf.check_write_permissions(out_file_dir_wav, gui_logger):
                    # Skip exporting or raise exception
                    return brir_data
                
                #create dir if doesnt exist
                output_file = Path(out_file_path)
                output_file.parent.mkdir(exist_ok=True, parents=True)
                
                #resample if samp_freq is not 44100
                if samp_freq != CN.SAMP_FREQ:
                    output_wav_ts = hf.resample_signal(output_wav_ts, new_rate = samp_freq,mode=resample_mode)
                
                hf.write2wav(file_name=out_file_path, data=output_wav_ts, bit_depth=bit_depth, samplerate=samp_freq)
            
                log_string = 'BRIR WAV True stereo saved to: ' + str(out_file_dir_wav)
                hf.log_with_timestamp(log_string, gui_logger) 
            


                
            if hesuvi_export:

                #
                # --- 44.1 kHz HeSuVi Export (no resampling needed) ---
                #
                output_wav_he_44 = brir_out_44_he.T
                out_file_name = "_" + brir_name + ".wav"
                out_file_path = pjoin(out_file_dir_wav_44, out_file_name)
            
                # Check permissions
                if not hf.check_write_permissions(out_file_dir_wav_44, gui_logger):
                    return brir_data
            
                # Create directory if missing
                Path(out_file_path).parent.mkdir(parents=True, exist_ok=True)
            
                # Write 44.1k file
                hf.write2wav(
                    file_name=out_file_path,
                    data=output_wav_he_44,
                    bit_depth=bit_depth,
                    samplerate=44100
                )
            
                #
                # --- 48 kHz HeSuVi Export (always resample) ---
                #
                output_wav_he_48 = brir_out_44_he  # start from the 44.1k base
                output_wav_he_48 = output_wav_he_48.T
            
                # Resample to 48 kHz
                output_wav_he_48 = hf.resample_signal(
                    output_wav_he_48,
                    new_rate=48000,
                    mode=resample_mode
                )
            
                out_file_path = pjoin(out_file_dir_wav_48, out_file_name)
            
                # Check permissions
                if not hf.check_write_permissions(out_file_dir_wav_48, gui_logger):
                    return brir_data
            
                # Create directory
                Path(out_file_path).parent.mkdir(parents=True, exist_ok=True)
            
                # Write 48k file
                hf.write2wav(
                    file_name=out_file_path,
                    data=output_wav_he_48,
                    bit_depth=bit_depth,
                    samplerate=48000
                )
            
                # Log completion
                hf.log_with_timestamp(
                    f"BRIR HeSuVi 44.1kHz + 48kHz WAVs saved to: {out_file_dir_wav_44} and {out_file_dir_wav_48}",
                    gui_logger
                )
            
            if multichan_export:
                #
                # 16-channel BRIR
                #
                output_wav_16ch = brir_out_16ch.transpose()  # shape (samples, channels)
                out_file_name = 'BRIR_16ch_' + brir_name + '.wav'
                out_file_path = pjoin(out_file_dir_wav, out_file_name)
                
                if not hf.check_write_permissions(out_file_dir_wav, gui_logger):
                    return brir_data
                
                # create dir if it doesn't exist
                output_file = Path(out_file_path)
                output_file.parent.mkdir(exist_ok=True, parents=True)
            
                # resample if samp_freq is not internal rate
                if samp_freq != CN.SAMP_FREQ:
                    output_wav_16ch = hf.resample_signal(output_wav_16ch, new_rate=samp_freq,mode=resample_mode)
            
                # Write 16-channel WAV
                hf.write2wav(file_name=out_file_path, data=output_wav_16ch, bit_depth=bit_depth, samplerate=samp_freq)
                hf.log_with_timestamp('BRIR WAV 16-channel saved to: ' + str(out_file_dir_wav), gui_logger)
            
                # --- Write channel mapping to text file ---
                mapping_file_name = 'BRIR_16ch_channel_mapping.txt'
                mapping_file_path = pjoin(out_file_dir_wav, mapping_file_name)
            
                mapping_lines = []
                mapping_lines.append(f"Export order: {multichan_mapping}")
                mapping_lines.append("\nAssigned channel indices:")
            
                for src in SOURCES_DICT:
                    if "ch16" in src:
                        ch_left, ch_right = src["ch16"]
                        mapping_lines.append(f"{src['name']}: left={ch_left}, right={ch_right}")
                if lfe_channels:
                    mapping_lines.append(f"LFE: left={lfe_channels[0]}, right={lfe_channels[1]}")
            
                with open(mapping_file_path, "w") as f:
                    f.write("\n".join(mapping_lines))
            
                hf.log_with_timestamp('16-channel mapping saved to: ' + str(mapping_file_path), gui_logger)
    
  
            
            #
            ## write SOFA file
            #
             
            if sofa_export == True:
                export_sofa_brir(primary_path=primary_path, brir_arr=brir_arr, brir_set_name=brir_name, output_samples=out_wav_samples_44, spatial_res=spatial_res if sofa_spatial_res is None else sofa_spatial_res, samp_freq=samp_freq, sofa_conv=sofa_conv, gui_logger=gui_logger, resample_mode=resample_mode)
        
    
 
    
    except Exception as ex:
        log_string = 'Failed to export BRIRs'
        hf.log_with_timestamp(log_string=log_string, gui_logger=gui_logger, log_type = 2, exception=ex)#log error
            
    # get the end time
    et = time.time()

    # get the execution time
    elapsed_time = et - st
    if CN.LOG_INFO == True:
        logging.info('Execution time:' + str(elapsed_time) + ' seconds')
        
        
    return brir_data#return dict list even if empty
        

def ensure_dir(path):
    Path(path).parent.mkdir(exist_ok=True, parents=True)

def generate_direction_matrix(spatial_res=1, variant=1, brir_meta_dict={}):
    """
    Function returns a numpy array containing a matrix of elevations and azimuths marked for export (variant) or processing
    :param spatial_res: processing resolution index; MHR is SOFA-only and rejected here
    :param variant: int,  0 = full range for processing, 1 = reduced set of directions intended for reducing post processing, 2 = reduced set of directions intended for dataset wav export only, 3 = reduced dataset wav flagged (specified directions),
    """

    # 2026-12-18: MHR layouts are built at SOFA export, not in processing matrices.
    if spatial_res == CN.SPATIAL_RES_MHR_INDEX:
        raise ValueError("MHR is SOFA-only; use High processing for direction matrices.")

    try:
 
        if spatial_res >= 0 and spatial_res < CN.NUM_SPATIAL_RES:
            elev_min=CN.SPATIAL_RES_ELEV_MIN_IN[spatial_res] 
            elev_max=CN.SPATIAL_RES_ELEV_MAX_IN[spatial_res] 
            elev_min_out=CN.SPATIAL_RES_ELEV_MIN_WAV_OUT[spatial_res] 
            elev_max_out=CN.SPATIAL_RES_ELEV_MAX_WAV_OUT[spatial_res] 
            elev_nearest=CN.SPATIAL_RES_ELEV_NEAREST_IN[spatial_res] #as per hrir dataset
            elev_nearest_process=CN.SPATIAL_RES_ELEV_NEAREST_PR[spatial_res] 
            elev_nearest_out=CN.SPATIAL_RES_ELEV_NEAREST_WAV_OUT[spatial_res] 
            azim_nearest=CN.SPATIAL_RES_AZIM_NEAREST_IN[spatial_res] 
            azim_nearest_process=CN.SPATIAL_RES_AZIM_NEAREST_PR[spatial_res] 
            azim_nearest_out=CN.SPATIAL_RES_AZIM_NEAREST_WAV_OUT[spatial_res] 
            azim_elev_range_gui=CN.ELEV_ANGLES_WAV_ALL[spatial_res] 
        else:
            raise ValueError('Invalid spatial resolution')
           
        output_azims = int(360/azim_nearest)
        output_elevs = int((elev_max-elev_min)/elev_nearest +1)
        
        #create numpy array to return
        direction_matrix=np.zeros((output_elevs,output_azims,1,1))  
        
        #available horizontal range for channel config, visible in gui (might not be all)
        azim_horiz_range_gui = CN.AZ_ANGLES_ALL_WAV_CIRC
        
        elev_list = []
        azim_list = []
        #grab elev and azim selections for reduced dataset case which only exports desired directions (equalizer APO outputs)
        if variant == 3 and brir_meta_dict: 
            elev_list=(brir_meta_dict.get('elev_list'))
            azim_list=(brir_meta_dict.get('azim_list'))

        #write stereo wav for each elev and az
        for elev in range(output_elevs):
            elev_deg = int(elev_min + elev*elev_nearest)
            for azim in range(output_azims):
                azim_deg = int(azim*azim_nearest)
                azim_deg_wav = int(0-azim_deg) if azim_deg < 180 else int(360-azim_deg)
                
 
                #reduced dataset flagged case - wav output for specific directions (equalizer APO outputs)
                if variant == 3:
                    if elev_deg in elev_list and (azim_deg_wav in azim_list or azim_deg in CN.AZIM_EXTRA_RANGE_CIRC):
                        #populate matrix with 1 if direction applicable
                        direction_matrix[elev][azim][0][0] = 1
                #reduced set of directions for post processing or dataset export WAV output
                elif variant == 1 or variant == 2:
                    #limited elevation range and azimuth resolution for spatial res 0 and 1
                    if spatial_res == 0 or spatial_res == 1: 
                        if (elev_deg >= elev_min_out and elev_deg <= elev_max_out) and (elev_deg%elev_nearest_out == 0 or elev_deg in azim_elev_range_gui) and (azim_deg%azim_nearest_out == 0 or azim_deg in azim_horiz_range_gui):  
                            direction_matrix[elev][azim][0][0] = 1
                    elif spatial_res == 2:
                        if variant == 2:#wav export variant is different for high and max, reduced elev range due to large size of dataset
                            if (elev_deg >= elev_min_out and elev_deg <= elev_max_out) and elev_deg%elev_nearest_out == 0 and azim_deg%azim_nearest_out == 0:  
                                direction_matrix[elev][azim][0][0] = 1
                        else:#post processing variant, full dataset
                            if elev_deg%elev_nearest_out == 0 and azim_deg%azim_nearest_out == 0:  
                                direction_matrix[elev][azim][0][0] = 1
                #full dataset for variant 0 = processing matrix
                else:
                    if (elev_deg%elev_nearest_process == 0 and azim_deg%azim_nearest_process == 0):
                        direction_matrix[elev][azim][0][0] = 1
                        
        
    except Exception as ex:
        logging.error("Error occurred", exc_info = ex)
        
    return direction_matrix



        


def remove_brirs(primary_path, gui_logger=None):
    """
    Function deletes BRIRs and E-APO configs stored in a specified directory
    """
    out_file_dir_wav = pjoin(primary_path, CN.PROJECT_FOLDER_BRIRS)
    output_config_path = pjoin(primary_path, CN.PROJECT_FOLDER_CONFIGS_BRIR)
    output_hesuvi_path = pjoin(primary_path, CN.PROJECT_FOLDER,'HeSuVi','hrir')
    
    
    try:
        
        if os.path.exists(out_file_dir_wav):
            shutil.rmtree(out_file_dir_wav)
            log_string_a = 'Deleted folder and contents: ' + out_file_dir_wav 
            hf.log_with_timestamp(log_string_a, gui_logger) 
                
        if os.path.exists(output_config_path):
            shutil.rmtree(output_config_path)
            log_string_b = 'Deleted folder and contents: ' + output_config_path
            hf.log_with_timestamp(log_string_b, gui_logger) 
    
        if os.path.exists(output_hesuvi_path):
            shutil.rmtree(output_hesuvi_path)
            log_string_c = 'Deleted folder and contents: ' + output_hesuvi_path
            hf.log_with_timestamp(log_string_c, gui_logger)
    
    except Exception as ex:
        log_string = 'Failed to delete folders: ' + out_file_dir_wav + ' & ' + output_config_path
        hf.log_with_timestamp(log_string=log_string, gui_logger=gui_logger, log_type = 2, exception=ex)#log error
            
            
def remove_select_brirs(primary_path, brir_set, gui_logger=None):
    """
    Function deletes BRIRs in a specified directory
    """
    out_file_dir_brirs = pjoin(primary_path, CN.PROJECT_FOLDER_BRIRS)
    original_set_name =  brir_set.replace(" ", "_")

    try:
        
        for root, dirs, file in os.walk(out_file_dir_brirs):
            for dir in dirs:
                if original_set_name in dir:
                    folder_path=os.path.join(root, dir)
                    shutil.rmtree(folder_path)
                    #os.rmdir(folder_path)
                    log_string_a = 'Deleted folder and contents: ' + folder_path 
                    hf.log_with_timestamp(log_string_a, gui_logger)
            
 
    except Exception as ex:
        log_string = 'Failed to delete folder: ' + out_file_dir_brirs
        hf.log_with_timestamp(log_string=log_string, gui_logger=gui_logger, log_type = 2, exception=ex)#log error
            
            


def export_sofa_brir(primary_path, brir_arr, brir_set_name, spatial_res, output_samples, samp_freq, resample_mode=CN.RESAMPLE_MODE_LIST[0], sofa_conv=None, gui_logger=None):
    """
    Compatibility wrapper for exporting BRIRs through the shared SOFA writer.
    """
    return export_sofa_ir(
        primary_path=primary_path,
        ir_arr=brir_arr,
        ir_set_name=brir_set_name,
        spatial_res=spatial_res,
        output_samples=output_samples,
        resample_mode=resample_mode,
        samp_freq=samp_freq,
        sofa_conv=sofa_conv,
        gui_logger=gui_logger,
        is_brir=True,
    )



def export_sofa_ir(primary_path, ir_arr, ir_set_name, spatial_res=2, output_samples=CN.TOTAL_SAMPLES_HRIR, resample_mode=CN.RESAMPLE_MODE_LIST[0], samp_freq=CN.SAMP_FREQ,
                   sofa_conv=None, gui_logger=None, is_brir=None):
    """
    Export either an HRIR or BRIR dataset to a SOFA file (auto-detect type by sample length).

    Parameters
    ----------
    primary_path : str
        Root project directory.
    ir_arr : np.ndarray
        4D array [elev, azim, ch, samples], HRIR or BRIR dataset.
    ir_set_name : str
        Name for output SOFA file.
    spatial_res : int
        Spatial/export layout index (0=low, 1=medium, 2=high, 3=MHR SOFA layout).
    output_samples : int
        Target number of samples (at 44.1kHz base).
    samp_freq : int
        Sampling rate (Hz).
    sofa_conv : str, optional
        SOFA convention (default auto-selected).
    gui_logger : object, optional
        GUI logger instance.
    is_brir : bool, optional
        True for BRIR, False for HRIR. If None, determined automatically by length.
    """
    now_datetime = datetime.now()

    try:
        # --- Handle 5D input with singleton first dimension ---
        if ir_arr.ndim == 5 and ir_arr.shape[0] == 1:
            ir_arr = ir_arr[0]

        if ir_arr.ndim != 4:
            raise ValueError(f"Expected 4D array [elev, azim, ch, samples], got shape {ir_arr.shape}")
    
        total_elev, total_azim, total_chan, total_samples = ir_arr.shape

        # --- 1. Auto-detect HRIR vs BRIR ---
        if is_brir is None:
            is_brir = total_samples >= 2048

        # --- 2. Select SOFA convention ---
        if sofa_conv is None:
            sofa_conv = 'SimpleFreeFieldHRIR'

        # --- 3. Spatial Resolution ---
        # 2026-12-18: MHR uses High as its source grid while emitting a distinct SOFA layout.
        if spatial_res == CN.SPATIAL_RES_MHR_INDEX:
            elev_min = CN.SPATIAL_RES_ELEV_MIN_IN[CN.SPATIAL_RES_HIGH_INDEX]
            elev_step = CN.SPATIAL_RES_ELEV_NEAREST_IN[CN.SPATIAL_RES_HIGH_INDEX]
            azim_step = CN.SPATIAL_RES_AZIM_NEAREST_IN[CN.SPATIAL_RES_HIGH_INDEX]
        elif 0 <= spatial_res < CN.NUM_SPATIAL_RES:
            elev_min = CN.SPATIAL_RES_ELEV_MIN_IN[spatial_res]
            elev_step = CN.SPATIAL_RES_ELEV_NEAREST_IN[spatial_res]
            azim_step = CN.SPATIAL_RES_AZIM_NEAREST_IN[spatial_res]
        else:
            raise ValueError("Invalid spatial resolution index")

        # --- 5. Adjust output length and Resample ---
        if not is_brir:
            output_samples = total_samples
        elif output_samples > total_samples:
            output_samples = max(total_samples, 4410)

        output_samples_re = round(output_samples * float(samp_freq) / CN.SAMP_FREQ)

        radius = 2.0 if is_brir else 1.0
        # 2026-12-18: Construct MHR positions from the High grid; generic exports keep blank filtering.
        if spatial_res == CN.SPATIAL_RES_MHR_INDEX:
            source_pos_array, selected_ir = build_mhr_measurements(ir_arr, radius=radius)
            total_directions = CN.MHR_MEASUREMENT_COUNT
        else:
            valid_indices = []
            for elev in range(total_elev):
                for azim in range(total_azim):
                    if np.any(ir_arr[elev, azim, :, :]):
                        valid_indices.append((elev, azim))

            total_directions = len(valid_indices)
            if total_directions == 0:
                raise ValueError("All IR directions are blank. Nothing to export.")

            source_pos_array = np.zeros((total_directions, 3))
            selected_ir = np.zeros((total_directions, total_chan, total_samples), dtype=ir_arr.dtype)
            for src_idx, (elev, azim) in enumerate(valid_indices):
                elev_deg = float(elev_min + elev * elev_step)
                azim_deg = float(azim * azim_step)
                source_pos_array[src_idx] = [azim_deg, elev_deg, radius]
                selected_ir[src_idx] = ir_arr[elev, azim]

        data_ir_array = np.zeros((total_directions, total_chan, output_samples_re))
        for src_idx in range(total_directions):
            ir_pair = selected_ir[src_idx, :, :output_samples].T
            if samp_freq != CN.SAMP_FREQ:
                ir_pair = hf.resample_signal(ir_pair, new_rate=samp_freq, mode=resample_mode)
                
            # Consistency fix
            if ir_pair.shape[0] != output_samples_re:
                if ir_pair.shape[0] > output_samples_re:
                    ir_pair = ir_pair[:output_samples_re, :]
                else:
                    pad_len = output_samples_re - ir_pair.shape[0]
                    ir_pair = np.pad(ir_pair, ((0, pad_len), (0, 0)))

            # SOFA expects [M, R, N] -> [Direction, Receiver/Channel, Samples]
            data_ir_array[src_idx, :, :] = ir_pair[:output_samples_re, :].T

        # --- 7. Build SOFA File ---
        app_version = CN.__version__
        sofa = SOFAFile(sofa_conv, sofaConventionsVersion=1.0, version=1.0)
        
        # Match dimensions to filtered resampled data
        sofa._M = total_directions
        sofa._N = output_samples_re
        
        # --- Attributes ---
        # RESTORED MANDATORY ATTRIBUTES
        sofa.GLOBAL_Organization = "ASH Toolset"
        sofa.GLOBAL_License = "Creative Commons Attribution 4.0 International (CC-BY-4.0)"
        sofa.GLOBAL_ApplicationName = "ASH Toolset"
        sofa.GLOBAL_ApplicationVersion = app_version
        sofa.GLOBAL_AuthorContact = "srpearce55@gmail.com"
        sofa.GLOBAL_Comment = "Generated by ASH Toolset. " if is_brir else "Generated by ASH Toolset (HRIR)"
        sofa.GLOBAL_History = "N/A"
        sofa.GLOBAL_References = "https://sourceforge.net/projects/ash-toolset/"
        sofa.GLOBAL_DateCreated = now_datetime
        sofa.GLOBAL_DateModified = now_datetime
        sofa.GLOBAL_Title = ir_set_name
        sofa.GLOBAL_DatabaseName = "ASH Toolset"
        sofa.GLOBAL_ListenerShortName = "User"
        if sofa_conv == 'SimpleFreeFieldHRIR':
            sofa.GLOBAL_RoomType = "free field"
        else:
            sofa.GLOBAL_RoomType = "Reverberant" if is_brir else "Free field"
        
        # Coordinate metadata
        sofa.ListenerPosition_Type = "cartesian"
        sofa.ReceiverPosition_Type = "cartesian"
        sofa.SourcePosition_Type = "spherical"
        sofa.SourcePosition_Units = "degree, degree, meter"
        sofa.Data_SamplingRate_Units = "hertz"

        # --- Metadata Logic ---
        sofa.ListenerPosition = np.array([[0.0, 0.0, 0.0]])
        sofa.SourcePosition = source_pos_array
        sofa.EmitterPosition = np.zeros((1, 3, 1))
        
        # Fixed shape (2, 3, 1) for libmysofa/EasyEffects compatibility
        sofa.ReceiverPosition = np.array([[0.0, 0.09, 0.0], [0.0, -0.09, 0.0]]).reshape(2, 3, 1)

        if sofa_conv == 'SimpleFreeFieldHRIR':
            sofa.ListenerUp = np.array([[0.0, 0.0, 1.0]])
            sofa.ListenerView = np.array([[1.0, 0.0, 0.0]])

        # --- Audio Data ---
        sofa.Data_IR = data_ir_array
        sofa.Data_SamplingRate = [float(samp_freq)]
        sofa.Data_Delay = np.zeros((total_directions, total_chan)) # Size M,R

        # --- 10. Export ---
        subfolder = CN.PROJECT_FOLDER_BRIRS_SOFA if is_brir else CN.PROJECT_FOLDER_HRIRS_SOFA
        export_dir = Path(pjoin(primary_path, subfolder))
        export_dir.mkdir(parents=True, exist_ok=True)

        output_file = pjoin(export_dir, ir_set_name)


        if not hf.check_write_permissions(export_dir, gui_logger):
            hf.log_with_timestamp("Write permission denied.", gui_logger)
            return

        sofa.export(output_file)
        hf.log_with_timestamp(f"Exported SOFA: {output_file} ({total_directions} directions)", gui_logger)
        # MHR's measurements are deliberately built from mapped High data, not blank-filtered.
        if spatial_res != CN.SPATIAL_RES_MHR_INDEX:
            hf.log_with_timestamp(f"Excluded { (total_elev * total_azim) - total_directions } blank directions.", gui_logger)

    except Exception as ex:
        hf.log_with_timestamp(f"Failed to export SOFA: {ir_set_name}", gui_logger, log_type=2, exception=ex)


# 2026-12-18: MHR is an SOFA-only layout built from High data, not another processing grid.
# Its +70°/+80° rings and +90° pole reuse High's +60° measurements.
def build_mhr_measurements(ir_arr, radius):
    """Map a High-resolution IR grid to the 937 SOFA measurements used by MHR."""
    if not isinstance(ir_arr, np.ndarray) or ir_arr.ndim != 4:
        raise ValueError("MHR export requires a 4D High-resolution array [elev, azim, channels, samples].")

    source_min = CN.SPATIAL_RES_ELEV_MIN_IN[CN.SPATIAL_RES_HIGH_INDEX]
    source_max = CN.SPATIAL_RES_ELEV_MAX_IN[CN.SPATIAL_RES_HIGH_INDEX]
    source_elev_step = CN.SPATIAL_RES_ELEV_NEAREST_IN[CN.SPATIAL_RES_HIGH_INDEX]
    source_azim_step = CN.SPATIAL_RES_AZIM_NEAREST_IN[CN.SPATIAL_RES_HIGH_INDEX]
    expected_elevations = int((source_max - source_min) / source_elev_step) + 1
    expected_azimuths = int(360 / source_azim_step)

    if ir_arr.shape[:2] != (expected_elevations, expected_azimuths):
        raise ValueError(
            f"MHR export requires the High grid shape ({expected_elevations}, {expected_azimuths}, channels, samples); "
            f"got {ir_arr.shape}."
        )
    if ir_arr.shape[2] != 2 or ir_arr.shape[3] < 1:
        raise ValueError("MHR export requires two channels and at least one sample per direction.")
    if not np.issubdtype(ir_arr.dtype, np.number):
        raise ValueError("MHR export requires numeric IR data.")

    source_pos_array = np.empty((CN.MHR_MEASUREMENT_COUNT, 3), dtype=float)
    selected_ir = np.empty(
        (CN.MHR_MEASUREMENT_COUNT, ir_arr.shape[2], ir_arr.shape[3]),
        dtype=ir_arr.dtype,
    )
    measurement_index = 0

    # 2026-12-18: MHR's +70/+80 rings reuse High +60 data; the pole uses +60°/0°.
    for elevation in CN.MHR_ELEVATIONS:
        source_elevation = min(elevation, source_max)
        source_elev_index = int((source_elevation - source_min) / source_elev_step)
        for azimuth in CN.MHR_AZIMUTHS:
            source_azim_index = int(azimuth / source_azim_step)
            measurement = ir_arr[source_elev_index, source_azim_index]
            if not np.all(np.isfinite(measurement)) or not np.any(measurement):
                raise ValueError(
                    f"MHR requires usable High-resolution data at elevation {source_elevation}°, "
                    f"azimuth {azimuth}°."
                )
            source_pos_array[measurement_index] = [float(azimuth), float(elevation), radius]
            selected_ir[measurement_index] = measurement
            measurement_index += 1

    pole_measurement = ir_arr[int((source_max - source_min) / source_elev_step), 0]
    if not np.all(np.isfinite(pole_measurement)) or not np.any(pole_measurement):
        raise ValueError("MHR requires usable High-resolution data at +60°, 0° for the +90° pole.")
    source_pos_array[measurement_index] = [0.0, 90.0, radius]
    selected_ir[measurement_index] = pole_measurement

    return source_pos_array, selected_ir