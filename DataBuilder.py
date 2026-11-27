# written by Liangying, 08/30/2026

#%%
import pandas as pd
import numpy as np
import dask.dataframe as dd
from plotnine import *
import os 
from plotnine import *
import duckdb

#%%

def get_df(path_root, module, file):
    p = f"{path_root}\{module}\{file}.csv.gz"
    df = pd.read_csv(p, compression = "gzip", low_memory = False)
    return df


#%%
class MIMICIV_DataBuilder:
    def __init__(self, path_root):
        self.path_root = path_root
        self.df_admissions = get_df(path_root, "hosp", "admissions")
        self.df_patients = get_df(path_root, "hosp", "patients")
        self.df_diagnoses = get_df(path_root, "hosp", "diagnoses_icd")
        self.df_procedures = get_df(path_root, "hosp", "procedures_icd")
        self.df_drgcodes = get_df(path_root, "hosp", "drgcodes")
        self.df_diagnoses_lookup = get_df(path_root, "hosp", "d_icd_diagnoses")
        self.df_procedures_lookup = get_df(path_root, "hosp", "d_icd_procedures")

        self.df_icustays = get_df(path_root, "icu", "icustays")
        self.df_d_icd = get_df(path_root, "hosp", "d_icd_diagnoses")

    def extract_cohort_diagnoses(self, df_icd_cohort):
        icd_codes_cohort = df_icd_cohort['ICD-10'].dropna().unique().tolist() + df_icd_cohort['ICD-9'].dropna().unique().tolist()
        icd_codes_cohort_strip = [str(code).replace(".", "") for code in icd_codes_cohort]
        df_diagnoses_cohort = self.df_diagnoses[self.df_diagnoses['icd_code'].isin(icd_codes_cohort_strip)]
        #df_diagnoses_cohort.rename(columns = {'hadm_id':'hadm_id_IEIdiagnoses'}, inplace = True)

        subject_ids_cohort = df_diagnoses_cohort['subject_id'].unique().tolist()
        return df_diagnoses_cohort, subject_ids_cohort

        #df_diagnoses_cohort: subject_id, hadm_id, seq_num, icd_code, icd_version
        #note that this diagnoses table is incomplete for [subject_id, hadm_id] as only admissions with recorded IEI diagnoses are included.
        #therefore, this df_diagnoses_cohort table is not suitable for merging with other tables using the key [subject_id, hadm_id] 
        #as it will result in missing records for admissions without IEI diagnoses. 
        #therefore, using key [subject_id] only when merging with other tables to avoid missing records for admissions without IEI diagnoses.

    def extract_cohort_diagnoses_hypogam(self, df_icd_IEI_hypogam, subject_ids_cohort):
        icd_codes_cohort = df_icd_IEI_hypogam['ICD-10'].dropna().unique().tolist() + df_icd_IEI_hypogam['ICD-9'].dropna().unique().tolist()
        icd_codes_cohort_strip = [str(code).replace(".", "") for code in icd_codes_cohort]
        subject_ids_hypogam = self.df_diagnoses[self.df_diagnoses['icd_code'].isin(icd_codes_cohort_strip)]['subject_id'].unique().tolist()
        subject_ids_hypogam_filter = [
           id for id in subject_ids_hypogam if id not in subject_ids_cohort
        ]
        df_diagnoses_cohort = self.df_diagnoses[self.df_diagnoses['icd_code'].isin(subject_ids_hypogam_filter)]
        return df_diagnoses_cohort, subject_ids_hypogam_filter

    def extract_cohort_patients(self, subject_ids_cohort):
        df_patients_cohort = self.df_patients[self.df_patients['subject_id'].isin(subject_ids_cohort)]
        return df_patients_cohort

        #df_patients_cohort: subject_id, gender, anchor_age, anchor_year, anchor_year_group, dod
    
    def extract_cohort_icustays(self, subject_ids_cohort):
        df_icustays_cohort = self.df_icustays[self.df_icustays['subject_id'].isin(subject_ids_cohort)]
        return df_icustays_cohort

        #df_icustays_cohort: subject_id, hadm_id, stay_id, first_careunit, last_careunit, intime, outtime, los

    def extract_cohort_admissions(self, subject_ids_cohort):
        df_admissions_cohort = self.df_admissions[self.df_admissions['subject_id'].isin(subject_ids_cohort)]
        return df_admissions_cohort

        #df_admissions_cohort: subject_id, hadm_id, admittime, dischtime, deathtime, admission_type, admit_provider_id, admission_location, discharge_location, insurance, language, marital_status, race, edregtime, edouttime, hospital_expire_flag.
    
    def build_ICUcohort(self, df_patients_cohort, df_icustays_cohort, df_admissions_cohort):

        #using df_diagnoses_cohort would result in missing records for admissions without IEI diagnoses
        #df_diagnoses_cohort_dod = pd.merge(df_diagnoses_cohort, self.df_patients[['subject_id', 'dod']].drop_duplicates(), how='left', on = 'subject_id')
        
        df_patient_dod_cohort = df_patients_cohort[['subject_id', 'dod']].drop_duplicates()
        df_admissions_cohort_dod = pd.merge(df_admissions_cohort[['subject_id', 'hadm_id', 'admittime', 'dischtime']].drop_duplicates(), df_patient_dod_cohort, how='left', on = 'subject_id')
        df_icustays_admissions_dod = pd.merge(df_icustays_cohort, df_admissions_cohort_dod, how='left', on = ['subject_id', 'hadm_id'])
        #must using key ['subject_id', 'hadm_id'] to identify the corresponding admissions for each icustays
    
        df_icustays_admissions_dod['admittime'] = pd.to_datetime(df_icustays_admissions_dod['admittime'])
        df_icustays_admissions_dod['dischtime'] = pd.to_datetime(df_icustays_admissions_dod['dischtime'])
        df_icustays_admissions_dod['intime'] = pd.to_datetime(df_icustays_admissions_dod['intime'])
        df_icustays_admissions_dod['outtime'] = pd.to_datetime(df_icustays_admissions_dod['outtime'])
        df_icustays_admissions_dod['dod'] = pd.to_datetime(df_icustays_admissions_dod['dod'])
        return df_icustays_admissions_dod

    def build_FirstICUcohort(self, df_cohort_icu, df_diagnoses_cohort):
        df_cohort_firsticu =(df_cohort_icu
         .sort_values(by = ['subject_id', 'intime'])   
         .dropna(subset = ['intime', 'outtime'])    
         .drop_duplicates(subset = ['subject_id'], keep = "first") 
         )  

        df_code_cohort = df_diagnoses_cohort[['subject_id', 'icd_code']].drop_duplicates()
        df_code_cohort['value'] = 1

        #multi-hot encoding for IEI subtypes
        df_code_cohort_pivot = (
            df_code_cohort
            .pivot_table(index = 'subject_id', columns = 'icd_code', values = 'value', fill_value = 0)
            .reset_index()
        )
        df_cohort_firsticu_code  = pd.merge(df_cohort_firsticu, df_code_cohort_pivot, how = 'left', on = 'subject_id')

        # remove patients who died before ICU/hospital discharge  
        mask_surviveICU = (
        (df_cohort_firsticu_code['dod'].isna())
        | (
            df_cohort_firsticu_code['dod'].notna()
            & (df_cohort_firsticu_code['outtime'] < df_cohort_firsticu_code['dod'])   # ICU discharge
          )
        )
        mask_surviveHospDisch = (
        (df_cohort_firsticu_code['dod'].isna())
        | (
            df_cohort_firsticu_code['dod'].notna()
             & (df_cohort_firsticu_code['dischtime'] < df_cohort_firsticu_code['dod'])  # hospital discharge
          )
        )
        subject_ids_surviveHospDisch = df_cohort_firsticu_code[mask_surviveHospDisch]['subject_id'].unique()

        df_cohort_firsticu_code_survive = df_cohort_firsticu_code[mask_surviveICU]  
        df_cohort_firsticu_code_survive['is_dead'] = df_cohort_firsticu_code_survive['dod'].notna().astype(int)
        return df_cohort_firsticu_code_survive, subject_ids_surviveHospDisch


    def build_FirstICUcohort_survt(self, df_cohort_firsticu_original, df_admissions_cohort):
        df_admissions_cohort['dischtime'] = pd.to_datetime(df_admissions_cohort['dischtime'])
        df_discht_last = (
            df_admissions_cohort
            .groupby('subject_id')['dischtime']
            .max()
            .reset_index(name = "discht_last")
        )

        df_cohort_firsticu_survt = (
            df_cohort_firsticu_original.merge(
                df_discht_last, on = "subject_id", how = "left"
            )
        )

        # the maximum time of follow up for each patient is exactly one year after their last hospital discharge. 
        df_cohort_firsticu_survt['last_time'] = df_cohort_firsticu_survt['dod'].fillna(df_cohort_firsticu_survt['discht_last'] + pd.DateOffset(years = 1))
        df_cohort_firsticu_survt['survt'] = (df_cohort_firsticu_survt['last_time'] - df_cohort_firsticu_survt['outtime']).dt.total_seconds() / (24 * 60 * 60)
        
        self.subject_ids_firsticu = df_cohort_firsticu_survt['subject_id'].unique().tolist()
        return df_cohort_firsticu_survt

    def build_FirstICUcohort_FW(self, df_cohort_firsticu_survt, FW):
        df_cohort_firsticu_FW = df_cohort_firsticu_survt.copy()
        df_cohort_firsticu_FW['is_dead_FW'] = (df_cohort_firsticu_FW['survt'] / 365.25 <= FW) .astype(int)
        return df_cohort_firsticu_FW

    def get_df_mortality_stats_subtypes(self, df_cohort_firsticu, df_icd_IEI):
        cols_subtypes = [cl for cl in df_cohort_firsticu.columns if cl not in ['subject_id', 'hadm_id', 'stay_id', 'first_careunit', 'last_careunit', 'intime', 'outtime', 'los', 'admittime', 'dischtime', 'dod', 'is_dead']] 

        #wide to long format based on IEI subtypes
        df_cohort_firsticu_long = (
            df_cohort_firsticu
            .melt(
                id_vars = ['subject_id', 'hadm_id', 'stay_id', 'first_careunit', 'last_careunit', 'intime', 'outtime', 'los', 'admittime', 'dischtime', 'dod', 'is_dead'],
                value_vars = cols_subtypes,
                var_name = 'subtype',
                value_name = 'has_subtype'
            )
            .query('has_subtype == 1')   # equal to df_cohort_firsticu_long[df_cohort_firsticu_long['has_subtype'] == 1]
        )

        df_cohort_firsticu_mortalityStats = (
            df_cohort_firsticu_long
            .drop(columns = ['has_subtype'])
            .groupby(['subtype', 'is_dead'])
            .size()
            .reset_index(name = 'count')
        )

        df_IEI_map = (
            df_icd_IEI
            .melt(
                id_vars = ['PI'],
                value_vars = ['ICD-10', 'ICD-9'],
                var_name = 'icd_version',
                value_name = 'subtype'
            )
            .dropna(subset = ['subtype'])
        )

        df_IEI_map['subtype'] = (
            df_IEI_map['subtype']
            .astype(str)
            .str.replace(".", "", regex = False)
            .str.strip()
        )

        df_cohort_firsticu_mortalityStats_map_subtypes = pd.merge(df_cohort_firsticu_mortalityStats, df_IEI_map, how = 'left', on = 'subtype')
        # need to mannualy modify it as single icd9 code can map to multiple IEI subtypes

        return df_cohort_firsticu_mortalityStats_map_subtypes

    def get_mortality_stats_subtypes(self, N):
        df_cohort_firsticu_mortalityStats_map_subtypes = pd.read_csv(os.path.join(path_project, "Data", "df_cohort_firsticu_mortalityStats_map_subtypes_revised.csv"))
        df_cohort_firsticu_mortalityStats_map_subtypes = df_cohort_firsticu_mortalityStats_map_subtypes.drop_duplicates()

        df_cohort_firsticu_mortalityStats_map_subtypes['percentage'] = df_cohort_firsticu_mortalityStats_map_subtypes['count'] / N * 100
        return df_cohort_firsticu_mortalityStats_map_subtypes

    #def get_mortality_stats_demographics(self, N, df_cohort_firsticu):

    # this is the entire trajectory until the last admission
    def get_disease_traj(self, df_cohort_firsticu):
        subject_ids_firsticu = df_cohort_firsticu['subject_id'].unique().tolist()

        df_disease_traj = (
            self.df_diagnoses[self.df_diagnoses['subject_id'].isin(subject_ids_firsticu)]
            .merge(
                self.df_d_icd[['icd_code', 'long_title']].drop_duplicates(), on = 'icd_code', how = "left"
                )
            .merge(
                df_cohort_firsticu[['subject_id', 'is_dead']].drop_duplicates(), on = 'subject_id', how = 'left'
            )
            )
        return df_disease_traj
        
    def get_disease_NAProb(self, df_admissions_cohort, df_cohort_firsticu):
        #df_diagnoses = MIMICIVdb.df_diagnoses
        #.subject_ids_firsticu = df_cohort_firsticu['subject_id'].unique().tolist()

        df_diagnoses_admissions_firsticu = (
        self.df_diagnoses[self.df_diagnoses['subject_id'].isin(self.subject_ids_firsticu)]
        .merge(df_admissions_cohort[['subject_id', 'hadm_id', 'admittime', 'dischtime']].drop_duplicates(), how='left', on=['subject_id', 'hadm_id'])
        .merge(df_cohort_firsticu[['subject_id', 'outtime', 'dod', 'is_dead']].drop_duplicates(), how = "left", on = "subject_id")
        )

        mask_prior_diagnoses = (
            df_diagnoses_admissions_firsticu['outtime'] >= df_diagnoses_admissions_firsticu['admittime']
                )
        df_prior_diagnoses_firsticu = df_diagnoses_admissions_firsticu[mask_prior_diagnoses]

        n = df_cohort_firsticu.groupby('is_dead')['subject_id'].nunique()
        self.n_deceased = n[1]
        self.n_censored = n[0]

        df_prior_diagnoses_firsticu_NAProb = (
            df_prior_diagnoses_firsticu[['subject_id', 'icd_code', 'is_dead']].drop_duplicates()
            .groupby(['icd_code', 'is_dead'])['subject_id']   # or directly size() as duplicates have already been dropped
            .nunique()
            .reset_index(name = "n")
        )

        df_prior_diagnoses_firsticu_NAProb['NAProb'] = (
            1
            - df_prior_diagnoses_firsticu_NAProb['n'] / 
            df_prior_diagnoses_firsticu_NAProb['is_dead'].map(
                {
                    0:self.n_censored,
                    1:self.n_deceased
                }
            )
        )

        df_d_icd = get_df(path_root, "hosp", "d_icd_diagnoses")
        df_prior_diagnoses_firsticu_NAProb = df_prior_diagnoses_firsticu_NAProb.merge(
            df_d_icd[['icd_code', 'long_title']].drop_duplicates(), on = 'icd_code', how = "left"
        )
        return df_prior_diagnoses_firsticu, df_prior_diagnoses_firsticu_NAProb


    def get_labevents_ProbNA(self, df_cohort_firsticu):
        #using hosp/labevents for labs and icu/chartevents for vital signs
        df_labevents = dd.read_csv(
            os.path.join(path_root, "hosp", "labevents.csv", "labevents.csv"),
            blocksize = "512MB",
            assume_missing=True
        )

        df_d_labitems = get_df(path_root, 'hosp', 'd_labitems')
        df_labevents['charttime'] = dd.to_datetime(df_labevents['charttime'])

        #subject_ids_firsticu = df_cohort_firsticu['subject_id'].unique().tolist()
        cols_labevents = ['subject_id', 'hadm_id', 'itemid', 'charttime', 'value', 'valuenum', 'valueuom',
                        'ref_range_lower', 'ref_range_upper', 'flag']

        df_labevents_firsticu = (
            df_labevents[df_labevents['subject_id'].isin(self.subject_ids_firsticu)][cols_labevents].drop_duplicates()
            .merge(df_cohort_firsticu[['subject_id', 'intime', 'outtime', 'is_dead']].drop_duplicates(), on = 'subject_id', how = "left")
            .query('intime <= charttime <= outtime')
        )

        df_labevents_firsticu_NAProb = (
            df_labevents_firsticu
            .dropna(subset = ['value', 'valuenum'], how = 'all')   # must dropping missing values first 
            .groupby(['itemid', 'is_dead'])['subject_id']
            .nunique()
            .rename('n')
            .reset_index()
            #.reset_index(name = "n")  # dasks does not support the name parameter
        )

        df_labevents_firsticu_NAProb['NAProb'] = (
            1 - 
            df_labevents_firsticu_NAProb['n'] / 
            df_labevents_firsticu_NAProb['is_dead'].map(
                {
                    0:self.n_censored,
                    1:self.n_deceased
                }
            )
        )

        df_labevents_firsticu_NAProb = df_labevents_firsticu_NAProb.compute()
        df_labevents_firsticu_NAProb = df_labevents_firsticu_NAProb.merge(
            df_d_labitems, on = 'itemid', how = "left"
        )
        return df_labevents_firsticu, df_labevents_firsticu_NAProb


    def get_chartevents_NAProb(self, df_cohort_firsticu):
        df_chartevents = dd.read_csv(
            os.path.join(path_root, "icu", "chartevents.csv", "chartevents.csv"),
            #compression="gzip"
            blocksize = "512MB",
            assume_missing=True
        )

        df_chartevents['charttime'] = dd.to_datetime(df_chartevents['charttime'])

        #subject_ids_firsticu = df_cohort_firsticu['subject_id'].unique().tolist()
        cols_chartvents = ['subject_id', 'hadm_id', 'itemid', 'charttime', 'value', 'valuenum', 'valueuom', 'warning']

        df_chartevents_firsticu = (
            df_chartevents[df_chartevents['subject_id'].isin(self.subject_ids_firsticu)][cols_chartvents].drop_duplicates()
            .merge(df_cohort_firsticu[['subject_id', 'intime', 'outtime', 'is_dead']].drop_duplicates(), on = 'subject_id', how = "left")
            .query('intime <= charttime <= outtime')
        )

        df_chartevents_firsticu_NAProb = (
            df_chartevents_firsticu
            .dropna(subset = ['value', 'valuenum'], how = 'all')   # must dropping missing values first 
            .groupby(['itemid', 'is_dead'])['subject_id']
            .nunique()
            .rename('n')
            .reset_index()
            #.reset_index(name = "n")  # dasks does not support the name parameter
        )

        df_chartevents_firsticu_NAProb['NAProb'] = (
            1 - 
            df_chartevents_firsticu_NAProb['n'] / 
            df_chartevents_firsticu_NAProb['is_dead'].map(
                {
                    0:self.n_censored,
                    1:self.n_deceased
                }
            )
        )

        df_chartevents_firsticu_NAProb = df_chartevents_firsticu_NAProb.compute()

        d_items = get_df(path_root, "icu", "d_items")
        df_chartevents_firsticu_NAProb = df_chartevents_firsticu_NAProb.merge(
            d_items, on = 'itemid', how = "left"
        )
        return df_chartevents_firsticu, df_chartevents_firsticu_NAProb

    def get_procedures_NAProb(self, df_cohort_firsticu):   
        df_procedures = dd.read_csv(
            os.path.join(path_root, "icu", "procedureevents.csv", "procedureevents.csv"),
            #compression="gzip"
            blocksize = "512MB",
            assume_missing=True
        )

        df_procedures['starttime'] = dd.to_datetime(df_procedures['starttime'])
        cols_procedures = ['subject_id', 'hadm_id', 'itemid', 'starttime', 'value', 'valueuom', 'location', 'locationcategory']

        df_procedures_firsticu = (
            df_procedures[df_procedures['subject_id'].isin(self.subject_ids_firsticu)][cols_procedures].drop_duplicates()
            .merge(df_cohort_firsticu[['subject_id', 'intime', 'outtime', 'is_dead']].drop_duplicates(), on = 'subject_id', how = "left")
            .query('intime <= starttime <= outtime')
        )

        df_procedures_firsticu_NAProb = (
            df_procedures_firsticu
            .dropna(subset = ['itemid'])   # must dropping missing values first 
            .groupby(['itemid', 'is_dead'])['subject_id']
            .nunique()
            .rename('n')
            .reset_index()
            #.reset_index(name = "n")  # dasks does not support the name parameter
        )

        df_procedures_firsticu_NAProb['NAProb'] = (
            1 - 
            df_procedures_firsticu_NAProb['n'] / 
            df_procedures_firsticu_NAProb['is_dead'].map(
                {
                    0:self.n_censored,
                    1:self.n_deceased
                }
            )
        )

        df_procedures_firsticu_NAProb = df_procedures_firsticu_NAProb.compute()

        d_items = get_df(path_root, "icu", "d_items")
        df_procedures_firsticu_NAProb = df_procedures_firsticu_NAProb.merge(
            d_items, on = 'itemid', how = "left"
        )
        return df_procedures_firsticu, df_procedures_firsticu_NAProb

    def get_inputs_NAProb(self, df_cohort_firsticu):
        df_inputs = dd.read_csv(
            os.path.join(path_root, "icu", "inputevents.csv", "inputevents.csv"),
            #compression="gzip"
            blocksize = "512MB",
            assume_missing=True
        )

        df_inputs['starttime'] = dd.to_datetime(df_inputs['starttime'])
        cols_inputs = ['subject_id', 'hadm_id', 'itemid', 'starttime', 'endtime', 'rate', 'rateuom']
        df_inputs_firsticu = (
            df_inputs[df_inputs['subject_id'].isin(self.subject_ids_firsticu)][cols_inputs].drop_duplicates()
            .merge(df_cohort_firsticu[['subject_id', 'intime', 'outtime', 'is_dead']].drop_duplicates(), on = 'subject_id', how = "left")
            .query('intime <= starttime <= outtime')
        )      
           
        df_inputs_firsticu_NAProb = (
            df_inputs_firsticu
            .dropna(subset = ['itemid'])   # must dropping missing values first 
            .groupby(['itemid', 'is_dead'])['subject_id']
            .nunique()
            .rename('n')
            .reset_index()
            #.reset_index(name = "n")  # dasks does not support the name parameter
        )   

        df_inputs_firsticu_NAProb['NAProb'] = (
            1 - 
            df_inputs_firsticu_NAProb['n'] / 
            df_inputs_firsticu_NAProb['is_dead'].map(
                {
                    0:self.n_censored,
                    1:self.n_deceased
                }
            )
        )

        df_inputs_firsticu_NAProb = df_inputs_firsticu_NAProb.compute()

        d_items = get_df(path_root, "icu", "d_items")
        df_inputs_firsticu_NAProb = df_inputs_firsticu_NAProb.merge(
            d_items, on = 'itemid', how = "left"
        )
        return df_inputs_firsticu, df_inputs_firsticu_NAProb

    def get_outputs_NAProb(self, df_cohort_firsticu):
        df_outputs = dd.read_csv(
            os.path.join(path_root, "icu", "outputevents.csv", "outputevents.csv"),
            #compression="gzip"
            blocksize = "512MB",
            assume_missing=True
        )

        df_outputs['charttime'] = dd.to_datetime(df_outputs['charttime'])
        cols_outputs= ['subject_id', 'hadm_id', 'itemid', 'charttime', 'value', 'valueuom']
        df_outputs_firsticu = (
            df_outputs[df_outputs['subject_id'].isin(self.subject_ids_firsticu)][cols_outputs].drop_duplicates()
            .merge(df_cohort_firsticu[['subject_id', 'intime', 'outtime', 'is_dead']].drop_duplicates(), on = 'subject_id', how = "left")
            .query('intime <= charttime <= outtime')
        )      
           
        df_outputs_firsticu_NAProb = (
            df_outputs_firsticu
            .dropna(subset = ['itemid'])   # must dropping missing values first 
            .groupby(['itemid', 'is_dead'])['subject_id']
            .nunique()
            .rename('n')
            .reset_index()
            #.reset_index(name = "n")  # dasks does not support the name parameter
        )   

        df_outputs_firsticu_NAProb['NAProb'] = (
            1 - 
            df_outputs_firsticu_NAProb['n'] / 
            df_outputs_firsticu_NAProb['is_dead'].map(
                {
                    0:self.n_censored,
                    1:self.n_deceased
                }
            )
        )

        df_outputs_firsticu_NAProb = df_outputs_firsticu_NAProb.compute()

        d_items = get_df(path_root, "icu", "d_items")
        df_outputs_firsticu_NAProb = df_outputs_firsticu_NAProb.merge(
            d_items, on = 'itemid', how = "left"
        )
        return df_outputs_firsticu, df_outputs_firsticu_NAProb

    def get_df_feature_diagoses(self,df_subs, df_prior_diagnoses_firsticu, df_phecodes_filter):
        df_feature_diagoses = (
            df_prior_diagnoses_firsticu[df_prior_diagnoses_firsticu['icd_code'].isin(df_phecodes_filter['icd_code'])][['subject_id', 'icd_code', 'is_dead']].drop_duplicates()
            .merge(df_phecodes_filter[["icd_code", "phecode_new"]].drop_duplicates(), on = "icd_code", how = "left")
            )

        df_feature_diagoses_wide = (
            df_feature_diagoses
            .assign(value = 1)
            .pivot_table(index = "subject_id", columns = "phecode_new", values = "value", fill_value = 0)
            .reset_index()
        )

        df_feature_diagoses_wide_all = (
            df_subs
            .merge(df_feature_diagoses_wide, on = "subject_id", how = "left")
            .fillna(0)
        )
        return df_feature_diagoses_wide_all

    def get_df_feature_procedure(self, df_subs, df_procedure_sel, df_procedures_firsticu, df_procedures_firsticu_NAProb):
        df_procedure_sel = (
            df_procedure_sel
                .merge(df_procedures_firsticu_NAProb[['itemid', 'label', 'abbreviation']].drop_duplicates(),
                    on = "label", how = "left")
            )

        df_feature_procedure = (
            df_procedures_firsticu[['subject_id', 'itemid']].drop_duplicates()
            .merge(
                df_procedure_sel, on = "itemid", how = "left"
            )
        ).compute()

        df_feature_procedure_wide = (
            df_feature_procedure
            .assign(value = 1)
            .pivot_table(index = "subject_id", columns = "type", values = "value", fill_value = 0)
            .reset_index()
        )

        df_feature_procedure_wide_all = (
            df_subs
            .merge(df_feature_procedure_wide, on = "subject_id", how = "left")
            .fillna(0)
        )
        return df_feature_procedure_wide_all

    def get_df_feature_lab_last24(self, df_lab_sel, df_labevents_firsticu, df_labevents_firsticu_NAProb):
        df_labs = (
            df_lab_sel
            .merge(df_labevents_firsticu_NAProb[['itemid', 'label', 'fluid']].drop_duplicates(), on = "label", how = "left")
            .query('fluid == "Blood"')
            )  # one lab may have multiple itemids

        lab_itemid_list = df_labs['itemid'].unique()

        #can keep all columns
        #cols_lab  = ['subject_id', 'hadm_id', 'is_dead', 'itemid', 'charttime', 'outtime', 'value', 'valuenum', 'valueuom', 'ref_range_lower', 'ref_range_upper', 'flag']
        df_labevents_firsticu_sel = df_labevents_firsticu[df_labevents_firsticu['itemid'].isin(lab_itemid_list)].copy()
        df_labevents_firsticu_sel['time_diff'] = (
            df_labevents_firsticu_sel['outtime'] -
            df_labevents_firsticu_sel['charttime']
        )
        df_labevents_firsticu_sel = df_labevents_firsticu_sel[
            (df_labevents_firsticu_sel['time_diff'] >= pd.Timedelta(0)) &
            (df_labevents_firsticu_sel['time_diff'] <= pd.Timedelta(hours=24))
        ]
        df_labevents_firsticu_sel_last24 = (
            df_labevents_firsticu_sel
            .compute()
            .sort_values('charttime', ascending=False)
            .drop_duplicates(['subject_id', 'itemid'])
            .merge(
                df_labs[['itemid', 'label']].drop_duplicates(), on = "itemid", how = "left"
            )
        )
        df_lab_last24_wide = (
            df_labevents_firsticu_sel_last24[['subject_id', 'label', 'valuenum']]
            .pivot_table(
                index = "subject_id", columns = "label", values = "valuenum"
            )
            .reset_index()
        )
        return df_labevents_firsticu_sel_last24, df_lab_last24_wide

    def get_df_feature_lab(self, df_lab_sel, df_labevents_firsticu, df_labevents_firsticu_NAProb):
        df_labs = (
            df_lab_sel
            .merge(df_labevents_firsticu_NAProb[['itemid', 'label', 'fluid']].drop_duplicates(), on = "label", how = "left")
            .query('fluid == "Blood"')
            )  # one lab may have multiple itemids

        lab_itemid_list = df_labs['itemid'].unique()
        df_uom = (
                df_labevents_firsticu[df_labevents_firsticu['itemid'].isin(lab_itemid_list)][['itemid', 'valueuom']]
                .drop_duplicates().compute()
                )

        df_labs_uom = (
            df_labs.merge(
                df_uom, 
                on = "itemid", how = "left"
            )
        )

        cols_lab  = ['subject_id', 'itemid', 'value', 'valuenum', 'valueuom', 'ref_range_lower', 'ref_range_upper', 'flag']
        df_labevents_firsticu_sel = df_labevents_firsticu[df_labevents_firsticu['itemid'].isin(lab_itemid_list)][cols_lab]

        df_labevents_firsticu_sel = (
            df_labevents_firsticu_sel.merge(
                df_labs_uom[['itemid', 'label', 'type']].drop_duplicates(), on = "itemid", how = "left"
            )
        )

        df_lab_min = (
            df_labevents_firsticu_sel[df_labevents_firsticu_sel['type'].isin([0, 3])]
            .groupby(['subject_id', 'label'])['valuenum']
            .min()
            .reset_index()  # name does not work for dask
            .rename(columns = {'valuenum':'min'})
        ).compute()

        df_lab_max = (
            df_labevents_firsticu_sel[df_labevents_firsticu_sel['type'].isin([1, 3])]
            .groupby(['subject_id', 'label'])['valuenum']
            .max()
            .reset_index()
            .rename(columns = {'valuenum':'max'})
        ).compute()

        df_lab_min_wide = (
            df_lab_min
            .pivot_table(
                index = "subject_id", columns = "label", values = "min"
            )
            .add_suffix("_min")
            .reset_index()
        )

        df_lab_max_wide = (
            df_lab_max
            .pivot_table(
                index = "subject_id", columns = "label", values = "max"
            )
            .add_suffix("_max")
            .reset_index()
        )

        df_feature_lab_wide = (
            df_lab_min_wide
            .merge(df_lab_max_wide, on = "subject_id", how = "outer")
        )
        return df_feature_lab_wide
    
    def get_df_feature_GCS_last24(self, df_chartevents_firsticu, df_chartevents_firsticu_NAProb):
        label_gcs = ['GCS - Verbal Response', 'GCS - Eye Opening', 'GCS - Motor Response']
        df_gcs = df_chartevents_firsticu_NAProb[df_chartevents_firsticu_NAProb['label'].isin(label_gcs)][['itemid', 'label']].drop_duplicates()
        gcs_itemid_list = df_gcs['itemid'].unique()
        df_gcs_firsticu_sel = df_chartevents_firsticu[df_chartevents_firsticu['itemid'].isin(gcs_itemid_list)].copy()
        df_gcs_firsticu_sel['time_diff'] = (
            df_gcs_firsticu_sel['outtime'] -
            df_gcs_firsticu_sel['charttime']
        )
        df_gcs_firsticu_sel = df_gcs_firsticu_sel[
            (df_gcs_firsticu_sel['time_diff'] >= pd.Timedelta(0)) &
            (df_gcs_firsticu_sel['time_diff'] <= pd.Timedelta(hours=24))
        ]
        df_gcs_firsticu_sel_last24 = (
            df_gcs_firsticu_sel
            .compute()
            .sort_values('charttime', ascending=False)
            .drop_duplicates(['subject_id', 'itemid'])
            .merge(
                df_gcs[['itemid', 'label']].drop_duplicates(), on = "itemid", how = "left"
            )
        )
        df_gcs_firsticu_sel_last24_value = (
            df_gcs_firsticu_sel_last24[['subject_id', 'label', 'valuenum']].drop_duplicates()
            .pivot_table(
                index = "subject_id", columns = "label", values = "valuenum"
            )
        )
        df_gcs_firsticu_sel_last24_time = (
            df_gcs_firsticu_sel_last24[['subject_id', 'label', 'charttime']].drop_duplicates()
            .pivot_table(
                index = "subject_id", columns = "label", values = "charttime"
            )
        )

        gcs_complete = df_gcs_firsticu_sel_last24_time.notna().all(axis=1)
        df_gcs_firsticu_sel_last24_value['gcs_time_diff'] = np.nan

        df_gcs_firsticu_sel_last24_value.loc[gcs_complete, 'gcs_time_diff'] = (
            df_gcs_firsticu_sel_last24_time.loc[gcs_complete].max(axis=1) -
            df_gcs_firsticu_sel_last24_time.loc[gcs_complete].min(axis=1)
        ).dt.total_seconds() / 60

        df_gcs_firsticu_sel_last24_value['gcs_total'] = (
            df_gcs_firsticu_sel_last24_value[label_gcs].sum(axis=1, min_count=3)
        )
        df_gcs_firsticu_sel_last24_value.loc[
            df_gcs_firsticu_sel_last24_value['gcs_time_diff'] > 60,
            'gcs_total'
        ] = np.nan
        df_gcs_firsticu_sel_last24_value = df_gcs_firsticu_sel_last24_value.reset_index()
        df_gcs_last24_wide = df_gcs_firsticu_sel_last24_value[['subject_id', 'gcs_total']].drop_duplicates()
        return df_gcs_firsticu_sel_last24_value, df_gcs_last24_wide

    def get_df_feature_vital_last24(self, df_vital_sel, df_chartevents_firsticu, df_chartevents_firsticu_NAProb):
        df_vital_sel = (
            df_vital_sel
            .merge(df_chartevents_firsticu_NAProb[['itemid', 'label', 'abbreviation','unitname']].drop_duplicates(),
                on = "label", how = "left")
        )
        vital_itemid_list = df_vital_sel['itemid'].unique()

        df_chartevents_firsticu_sel = df_chartevents_firsticu[df_chartevents_firsticu['itemid'].isin(vital_itemid_list)].copy()
        df_chartevents_firsticu_sel['time_diff'] = (
            df_chartevents_firsticu_sel['outtime'] -
            df_chartevents_firsticu_sel['charttime']
        )
        df_chartevents_firsticu_sel = df_chartevents_firsticu_sel[
            (df_chartevents_firsticu_sel['time_diff'] >= pd.Timedelta(0)) &
            (df_chartevents_firsticu_sel['time_diff'] <= pd.Timedelta(hours=24))
        ]
        df_chartevents_firsticu_sel_last24 = (
            df_chartevents_firsticu_sel
            .compute()
            .sort_values('charttime', ascending=False)
            .drop_duplicates(['subject_id', 'itemid'])
            .merge(
                df_vital_sel[['itemid', 'label']].drop_duplicates(), on = "itemid", how = "left"
            )
        )
        df_vital_last24_wide = (
            df_chartevents_firsticu_sel_last24[['subject_id', 'label', 'valuenum']]
            .pivot_table(
                index = "subject_id", columns = "label", values = "valuenum"
            )
            .reset_index()
        )
        return df_chartevents_firsticu_sel_last24, df_vital_last24_wide

    def get_df_feature_vital(self, df_vital_sel, df_chartevents_firsticu, df_chartevents_firsticu_NAProb):
        df_vital_sel = (
            df_vital_sel
            .merge(df_chartevents_firsticu_NAProb[['itemid', 'label', 'abbreviation','unitname']].drop_duplicates(),
                on = "label", how = "left")
        )
        vital_itemid_list = df_vital_sel['itemid'].unique()

        cols_vital  = ['subject_id', 'itemid', 'value', 'valuenum', 'valueuom', 'warning']
        df_chartevents_firsticu_sel = df_chartevents_firsticu[df_chartevents_firsticu['itemid'].isin(vital_itemid_list)][cols_vital]

        df_chartevents_firsticu_sel = (
            df_chartevents_firsticu_sel.merge(
                df_vital_sel[['itemid', 'label', 'type']].drop_duplicates(), on = "itemid", how = "left"
            )
        )

        df_vital_min = (
            df_chartevents_firsticu_sel[df_chartevents_firsticu_sel['type'].isin([0, 3])]
            .groupby(['subject_id', 'label'])['valuenum']
            .min()
            .reset_index()
            .rename(columns = {'valuenum' : 'min'})
        ).compute()

        df_vital_max = (
            df_chartevents_firsticu_sel[df_chartevents_firsticu_sel['type'].isin([1, 3])]
            .groupby(['subject_id', 'label'])['valuenum']
            .max()
            .reset_index()
            .rename(columns = {'valuenum' : 'max'})
        ).compute()

        df_vital_min_wide = (
            df_vital_min
            .pivot_table(
                index = "subject_id", columns = "label", values = "min"
            )
            .add_suffix("_min")
        )

        df_vital_max_wide = (
            df_vital_max
            .pivot_table(
                index = "subject_id", columns = "label", values = "max"
            )
            .add_suffix("_max")
        )

        df_feature_vital_wide = (
            df_vital_min_wide
            .merge(df_vital_max_wide, on = "subject_id", how = "outer")
        )
        return df_feature_vital_wide

    def get_df_feature_inputs(self, df_subs, df_input_sel, df_inputs_firsticu, df_inputs_firsticu_NAProb):
        df_input_sel = (
        df_input_sel.merge(
            df_inputs_firsticu_NAProb[['itemid', 'label']].drop_duplicates(), 
            on = "label", how = "left"
        )
        )
        
        df_feature_inputs = (
            df_inputs_firsticu[['subject_id', 'itemid']].drop_duplicates()
            .merge(
                df_input_sel, on = "itemid", how = "left"
            )
        ).compute()

        df_feature_inputs_wide = (
            df_feature_inputs
            .assign(value = 1)
            .pivot_table(index = "subject_id", columns = "type", values = "value", fill_value = 0)
            .reset_index()
        )

        df_feature_inputs_wide_all = (
            df_subs
            .merge(df_feature_inputs_wide, on = "subject_id", how = "left")
            .fillna(0)
        )
        return df_feature_inputs_wide_all

    def get_df_feature_basic(self, df_cohort_firsticu_survt, df_patients_cohort, df_admissions_cohort, df_CCI_map):
        # age, gender, race, BMI, los, is_dead, survt
        df_feature_basic = (
            df_cohort_firsticu_survt[['subject_id', 'intime', 'los', 'is_dead', 'survt']].drop_duplicates()
            .merge(
                df_patients_cohort[['subject_id', 'anchor_age', 'anchor_year', 'gender']].drop_duplicates(),
                on = "subject_id", how = "left"
            )
        )

        df_feature_basic['age'] = df_feature_basic['anchor_age'] + (df_feature_basic['intime'].dt.year - df_feature_basic['anchor_year'])
        df_feature_basic.drop(columns = ['intime', 'anchor_age', 'anchor_year'], inplace = True)

        df_feature_basic = (
            df_feature_basic.merge(
                df_admissions_cohort[['subject_id', 'race']].drop_duplicates(), on = "subject_id", how = "left"
            )
        )

        race_mapping = {
        # White
        'WHITE': 'White',
        'WHITE - OTHER EUROPEAN': 'White',
        'WHITE - EASTERN EUROPEAN': 'White',
        'WHITE - BRAZILIAN': 'White',

        # Black
        'BLACK/AFRICAN AMERICAN': 'Black',
        'BLACK/AFRICAN': 'Black',
        'BLACK/CAPE VERDEAN': 'Black',
        'BLACK/CARIBBEAN ISLAND': 'Black',

        # Asian
        'ASIAN': 'Asian',
        'ASIAN - CHINESE': 'Asian',
        'ASIAN - SOUTH EAST ASIAN': 'Asian',
        'ASIAN - ASIAN INDIAN': 'Asian',

        # Hispanic / Latino
        'HISPANIC OR LATINO': 'Hispanic/Latino',
        'HISPANIC/LATINO - HONDURAN': 'Hispanic/Latino',
        'HISPANIC/LATINO - DOMINICAN': 'Hispanic/Latino',
        'HISPANIC/LATINO - PUERTO RICAN': 'Hispanic/Latino',
        'HISPANIC/LATINO - CUBAN': 'Hispanic/Latino',
        'HISPANIC/LATINO - GUATEMALAN': 'Hispanic/Latino',

        # Other
        'OTHER': 'Other',
        'PORTUGUESE': 'Other',

        # Unknown
        'UNKNOWN': 'Unknown',
        'UNABLE TO OBTAIN': 'Unknown',

        # Other race/ethnicity
        'AMERICAN INDIAN/ALASKA NATIVE': 'Other',
        }

        df_feature_basic['race'] = df_feature_basic['race'].map(race_mapping)
        df_feature_basic = (
            df_feature_basic.assign(
                _is_unknown=df_feature_basic['race'].eq('Unknown')
            )
            .sort_values(['subject_id', '_is_unknown'])
            .drop_duplicates('subject_id', keep='first')
            .drop(columns='_is_unknown')  # a patient may have multiple races: white, unknown
        )

        # hospital length of stay
        df_cohort_firsticu_survt['hos'] = (
            df_cohort_firsticu_survt['outtime'] -
            df_cohort_firsticu_survt['admittime']
        ).dt.total_seconds() / 86400

        df_feature_basic = (
            df_feature_basic
            .merge(df_cohort_firsticu_survt[['subject_id', 'hos']].drop_duplicates(), on = 'subject_id', how = 'left')
        )

        # CCI + admission + discharge facility
        df_cohort_firsticu_survt = (
            df_cohort_firsticu_survt
            .merge(df_CCI_map[['subject_id', 'hadm_id', 'CCI']].drop_duplicates(), 
                   on = ['subject_id', 'hadm_id'], how = 'left')
            .merge(df_admissions_cohort[['subject_id', 'hadm_id', 'admission_location']].drop_duplicates(), 
                   on = ['subject_id', 'hadm_id'], how = 'left')
            .merge(df_admissions_cohort[['subject_id', 'hadm_id', 'discharge_location']].drop_duplicates(), 
                   on = ['subject_id', 'hadm_id'], how = 'left')
        )
        df_feature_basic = (
            df_feature_basic
            .merge(df_cohort_firsticu_survt[['subject_id', 'CCI', 'admission_location', 'discharge_location']].drop_duplicates(),
                   on = 'subject_id', how = 'left')
        )

        df_feature_basic['admission_from_skilled_care'] = (
            df_feature_basic['admission_location']
            .eq('TRANSFER FROM SKILLED NURSING FACILITY')
            .astype(int)
        )

        df_feature_basic['discharge_to_skilled_care'] = (
            df_feature_basic['discharge_location']
            .isin(['SKILLED NURSING FACILITY', 'REHAB', 'CHRONIC/LONG TERM ACUTE CARE'])
            .astype(int)
        )

        df_feature_basic.drop(columns = ['admission_location', 'discharge_location'], inplace = True)

        df_omr = get_df(path_root, "hosp", "omr")
        bmi_list = ['BMI (kg/m2)', 'BMI']
        df_omr_BMI = df_omr[df_omr['result_name'].isin(bmi_list)]
        df_omr_BMI['result_value'] = pd.to_numeric(df_omr_BMI['result_value'], errors = "coerce")
        df_omr_BMI['chartdate'] = pd.to_datetime(df_omr_BMI['chartdate'])

        df_cohort_bmi = (
            df_cohort_firsticu_survt[['subject_id', 'outtime']].drop_duplicates()
            .merge(
                df_omr_BMI[['subject_id', 'chartdate', 'result_name', 'result_value']].drop_duplicates(),
                on = "subject_id", how = "left"
            )
        )

        df_cohort_bmi = (
            df_cohort_bmi[
                (df_cohort_bmi['chartdate'] <= df_cohort_bmi['outtime'])  # equals to .le
                & (df_cohort_bmi['chartdate'] >= (df_cohort_bmi['outtime'] - pd.Timedelta(days = 365)))  # .ge
                ]
        )

        df_cohort_bmi = (
            df_cohort_bmi
            .sort_values('chartdate', ascending = False)
            .drop_duplicates('subject_id', keep = "first")
        )

        mapping_hewe = {
            'Height (Inches)': 'height',
            'Height': 'height',
            'Weight': 'weight',
            'Weight (Lbs)': 'weight'
        }
        hewe_list = ['Height (Inches)', 'Height', 'Weight', 'Weight (Lbs)']
        df_cohort_hewe = df_omr[df_omr['result_name'].isin(hewe_list)]
        df_cohort_hewe['result_name'] = df_cohort_hewe['result_name'].map(mapping_hewe)

        df_cohort_hewe['result_value'] = pd.to_numeric(df_cohort_hewe['result_value'], errors = "coerce")
        df_cohort_hewe['chartdate'] = pd.to_datetime(df_cohort_hewe['chartdate'])

        df_cohort_hewe = (
            df_cohort_firsticu_survt[['subject_id', 'outtime']].drop_duplicates()
            .merge(
                df_cohort_hewe[['subject_id', 'chartdate', 'result_name', 'result_value']].drop_duplicates(),
                on = "subject_id", how = "left"
            )
            .merge(df_feature_basic[['subject_id', 'age']].drop_duplicates(), on = "subject_id", how = "left" )
        )

        df_cohort_hewe['age_18'] = df_cohort_hewe['age'] - 18

        mask_weight = (
            df_cohort_hewe['chartdate'].le(df_cohort_hewe['outtime'])
            & df_cohort_hewe['chartdate'].ge(df_cohort_hewe['outtime'] - pd.Timedelta(days = 365))
        )

        mask_height = (
            (df_cohort_hewe['chartdate'].le(df_cohort_hewe['outtime'])
            & df_cohort_hewe['age_18'].ge(0)
            & df_cohort_hewe['chartdate'].ge(df_cohort_hewe['outtime'] - pd.to_timedelta(df_cohort_hewe['age_18'] * 365, unit = "D")))

            | (df_cohort_hewe['chartdate'].le(df_cohort_hewe['outtime'])
                & df_cohort_hewe['age_18'].le(0)
                & df_cohort_hewe['chartdate'].ge(df_cohort_hewe['outtime'] - pd.Timedelta(days = 365)))
        )

        df_cohort_hewe = (
            df_cohort_hewe[mask_weight & mask_height]
            .sort_values('chartdate', ascending = False)
            .drop_duplicates(['subject_id', 'result_name'])
        )

        df_cohort_hewe_wide = (
            df_cohort_hewe
            .pivot_table(
                index = 'subject_id',
                columns = 'result_name',
                values = 'result_value'
            )
            .reset_index()
        )

        df_cohort_hewe_wide['BMI_cal'] =  (
            df_cohort_hewe_wide["weight"] * 703
            / df_cohort_hewe_wide["height"] ** 2
        )

        df_feature_bmi = (
            df_cohort_bmi[['subject_id', 'result_value']].drop_duplicates()
            .merge(
                df_cohort_hewe_wide[['subject_id', 'BMI_cal']].drop_duplicates(),
                on = 'subject_id', how = 'outer'
            )
        )
        df_feature_bmi['BMI'] = df_feature_bmi['result_value'].fillna(df_feature_bmi['BMI_cal'])

        df_feature_basic = (
            df_feature_basic.merge(
                df_feature_bmi[['subject_id', 'BMI']].drop_duplicates(),
                on = "subject_id", how = "left"
            )
        )
        return df_feature_basic

    def get_df_feature_wide_final(self, df_feature_diagoses_wide_all, df_feature_procedure_wide_all, df_feature_lab_wide, df_feature_vital_wide, df_feature_inputs_wide_all, df_feature_basic, df_gcs_wide):
        df_feature_wide_all = (
            df_feature_diagoses_wide_all
            .merge(df_feature_procedure_wide_all, on = "subject_id", how = "outer")
            .merge(df_feature_lab_wide, on = "subject_id", how = "outer")
            .merge(df_feature_vital_wide, on = "subject_id", how = "outer")
            .merge(df_feature_inputs_wide_all, on = "subject_id", how = "outer")
            .merge(df_gcs_wide, on = 'subject_id', how = 'outer')
        )
        df_feature_wide_final = (
            df_feature_basic.merge(
                df_feature_wide_all, on = "subject_id", how = "outer"
            )
        )
        return df_feature_wide_final
