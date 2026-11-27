# written by Liangying, 10/06/2026

import pickle
import joblib

import pandas as pd
import numpy as np
import os
import joblib
import argparse

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, StratifiedGroupKFold, RepeatedStratifiedKFold
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, SimpleImputer, KNNImputer
from sklearn.preprocessing import PowerTransformer, StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sksurv.linear_model import CoxnetSurvivalAnalysis, CoxPHSurvivalAnalysis
from sksurv.util import Surv
from sksurv.metrics import concordance_index_censored
from sksurv.metrics import cumulative_dynamic_auc
from sksurv.metrics import brier_score, integrated_brier_score
from sksurv.nonparametric import kaplan_meier_estimator
import shap

from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test

from xgboost import XGBRegressor
from sksurv.ensemble import RandomSurvivalForest, GradientBoostingSurvivalAnalysis

from XGBoostSurvivalWrapper import XGBoostSurvivalWrapper

from plotnine import *
import matplotlib.pyplot as plt

import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

import importlib
import XGBoostSurvivalWrapper
importlib.reload(XGBoostSurvivalWrapper)
XGBoostSurvivalWrapper = XGBoostSurvivalWrapper.XGBoostSurvivalWrapper

class SurvivalML():
    def __init__(self, df_feature_wide_final):
        self.df_feature_wide_final = df_feature_wide_final.copy(deep = True)

        mice = IterativeImputer(
                max_iter=10,    
                initial_strategy = 'median',
                random_state = 46)
        mice.set_output(transform="pandas")  # transform nparray to dataframe

        scaler = StandardScaler()
        scaler.set_output(transform="pandas") 

        self.imputers = {
            "MICE": mice,
            "None": "passthrough",
            "KNN": KNNImputer(n_neighbors=3),
            #"missforest":MissForest(random_state = 13),
            "Simple": SimpleImputer(strategy = 'most_frequent')
        } 

        self.transformers = {
            "yeo": PowerTransformer(method = 'yeo-johnson'),
            "None": "passthrough"
        }

        self.scalers = {
            "standard": scaler,
            "minmax": MinMaxScaler(),
            "None": "passthrough"
        }

    def onehot_encoder(self, df_feature_wide_final, model_name):
        df_feature_wide_final = df_feature_wide_final.copy(deep = True)
        gender_map = {
                        "M": 0,
                        "F": 1
                    }
        df_feature_wide_final['gender'] = df_feature_wide_final['gender'].map(gender_map)
        df_feature_wide_final = df_feature_wide_final.rename(columns = {'gender':'gender_F'})

        # one-hot encoding for category variables; drop one category as reference for CoxPH and Coxnet
        if model_name in ['Coxnet', 'Coxph']:
            df_feature_wide_onehot = pd.get_dummies(
                df_feature_wide_final,
                columns = ['race'],
                drop_first = True,
                dtype = int
            )
        else:
            df_feature_wide_onehot = pd.get_dummies(
                df_feature_wide_final,
                columns = ['race'],
                drop_first = False,
                dtype = int
            )
        return df_feature_wide_onehot

    def get_X_y(self, df_feature_wide_onehot):
        cols_model = [cl for cl in df_feature_wide_onehot.columns if cl not in ['subject_id', 'survt', 'is_dead']]
        X_train = df_feature_wide_onehot[cols_model]

        y_train_surv = Surv.from_arrays(
            event = df_feature_wide_onehot['is_dead'],
            time = df_feature_wide_onehot['survt']
        )

        #self.X_train = X_train
        #self.y_train_surv = y_train_surv
        return X_train, y_train_surv

    def cal_corr_matrix(self, X_train, corr_thr):
        imputer = self.imputers['MICE']
        # because the outcome is unavailable at prediction time, X_train without y_train is used for imputation, and then appiled to the test set.
        X_train_imp = imputer.fit_transform(X_train)
        X_train_imp = pd.DataFrame(
            X_train_imp,
            columns = X_train.columns,
            index = X_train.index
        )

        X_train_imp_corr = X_train_imp.corr(method = "spearman").abs()
        X_train_imp_corr_upper = X_train_imp_corr.where(
            np.triu(np.ones(X_train_imp_corr.shape), k = 1).astype(bool)
        )

        high_corr_pairs = []
        for feature1 in X_train_imp_corr_upper.columns:
            for feature2 in X_train_imp_corr_upper.columns:
                corr = X_train_imp_corr_upper.loc[feature1, feature2]
                if pd.notna(corr) and corr > corr_thr:
                    high_corr_pairs.append(
                        (feature1, feature2, corr)
                    )
        return high_corr_pairs

    def drop_feature_corr(self, X_train, list_feature_drop):
        X_train_drop = X_train.drop(columns = list_feature_drop)
      #  self.X_train_drop = X_train_drop
        return X_train_drop

    def get_preproc(self, X_train_drop):
        imputer = self.imputers['MICE']
        X_train_drop_imp = imputer.fit_transform(X_train_drop)

        X_train_drop_imp = pd.DataFrame(
            X_train_drop_imp,
            columns = X_train_drop.columns,
            index = X_train_drop.index
        )

        # standardize eveything including binaries for a common scale of penalizing
        scaler = self.scalers['standard']
        X_train_drop_imp_scale = scaler.fit_transform(X_train_drop_imp)

        X_train_drop_imp_scale = pd.DataFrame(
            X_train_drop_imp_scale,
            columns = X_train_drop.columns,
            index = X_train_drop.index
        )
        return imputer, scaler, X_train_drop_imp_scale
    
    def get_preproc_split(self, X_train_drop, X_test_drop):
        imputer = self.imputers['MICE']
        X_train_drop_imp = imputer.fit_transform(X_train_drop)
        X_test_drop_imp = imputer.transform(X_test_drop)

        X_train_drop_imp = pd.DataFrame(
            X_train_drop_imp,
            columns = X_train_drop.columns,
            index = X_train_drop.index
        )
        X_test_drop_imp = pd.DataFrame(
            X_test_drop_imp,
            columns = X_test_drop.columns,
            index = X_test_drop.index
        )

        scaler = self.scalers['standard']
        X_train_drop_imp_scale = scaler.fit_transform(X_train_drop_imp)
        X_test_drop_imp_scale = scaler.transform(X_test_drop_imp)

        X_train_drop_imp_scale = pd.DataFrame(
            X_train_drop_imp_scale,
            columns = X_train_drop.columns,
            index = X_train_drop.index
        )
        X_test_drop_imp_scale = pd.DataFrame(
            X_test_drop_imp_scale,
            columns = X_test_drop.columns,
            index = X_test_drop.index
        )
        return X_train_drop_imp_scale, X_test_drop_imp_scale

    def define_models(self):
            self.models = {
                "XGBoostSurvival": XGBoostSurvivalWrapper(
                    objective = "survival:cox",
                    eval_metric="cox-nloglik",
                    tree_method="hist",
                    # n_jobs = -1,
                    random_state = 117
                   ),
                "RSF": RandomSurvivalForest(
                  #  n_estimators = 500,
                  # n_jobs = -1,
                    random_state = 152
                ),
                "GBMSurvival": GradientBoostingSurvivalAnalysis(
                    loss = "coxph",
                    random_state = 364
                 #  n_jobs = -1
                ),
                "Coxph": CoxPHSurvivalAnalysis(
                    alpha = 0.0,
                    ties = "breslow"
                )
            }

    def find_pipe(self, model_name):
        if model_name == "XGBoostSurvival":
            pipe = Pipeline([
                ('preproc1', self.imputers['None']),    # mice on all columns including norminal variables
                ('model', self.models.get(model_name))
            ])
        elif model_name in ['Coxph', 'Coxnet']:
            pipe = Pipeline([
                ('preproc1', self.imputers['MICE']),    # mice on all columns including norminal variables
                ('preproc2', self.scalers['standard']),
                ('model', self.models.get(model_name))
            ])
        else:
            pipe = Pipeline([
                ('preproc1', self.imputers['MICE']),    # mice on all columns including norminal variables
                ('model', self.models.get(model_name))
            ])
        return pipe

    def find_param_grid(self, model_name):
        if model_name == "Coxph":
            param_grid = {}

        if model_name == "XGBoostSurvival":
            param_grid = [
            {
                'model': [self.models.get(model_name)],   # 'model' is defined in Pipeline
                'model__learning_rate': [0.005, 0.01, 0.02],
                'model__n_estimators': [300, 500, 800],
                'model__max_depth': [1, 2, 3],   
                'model__subsample': [0.6, 0.8],
                'model__min_child_weight': [0.8, 1],
                'model__colsample_bytree': [0.8, 1]   
                #"model__reg_alpha": [0, 1, 5],
                #"model__reg_lambda": [5, 10, 30],
                #"model__gamma": [0, 0.5, 2]
            }]

        if model_name == "RSF":
            param_grid = [
            {
                'model': [self.models.get(model_name)],   # 'model' is defined in Pipeline
                'model__n_estimators': [500],
                'model__max_depth': [2, 3, 4],
                'model__max_features': [1, 2, "sqrt"],
                'model__min_samples_leaf': [5, 10, 15],
                'model__min_samples_split': [10, 15, 20]
            }]

        if model_name == "GBMSurvival":
            # param_grid = [
            # {
            #     'model': [self.models.get(model_name)],   # 'model' is defined in Pipeline
            #     'model__n_estimators': [100, 300, 500],
            #     'model__learning_rate': [0.01, 0.05, 0.1],
            #     'model__max_depth': [2, 3, 4],
            #     'model__min_samples_leaf': [5, 10, 15],
            #     'model__min_samples_split': [10, 15, 20],
            #     "model__subsample": [0.8, 1.0],
            # }]
            #  param_grid = [
            # {
            #     'model': [self.models.get(model_name)],   # 'model' is defined in Pipeline
            #     'model__n_estimators': [100, 300, 500],
            #     'model__learning_rate': [0.01, 0.05, 0.1],
            #     'model__max_depth': [1, 2, 3],
            #     'model__min_samples_leaf': [5, 10, 15],
            #     'model__min_samples_split': [10, 15, 20],
            #     "model__subsample": [0.6, 0.8],
            # }] 
            param_grid = [
            {
                'model': [self.models.get(model_name)],   # 'model' is defined in Pipeline
                'model__n_estimators': [100, 300, 500],
                'model__learning_rate': [0.01, 0.05, 0.1],
                'model__max_depth': [1, 2, 3],
                'model__min_samples_leaf': [5, 10, 15],
                'model__min_samples_split': [10, 15, 20],
                "model__subsample": [0.8, 1.0],
            }] 
        return param_grid

    def cindex_scorer(self, estimator, X, y):
        pred = estimator.predict(X)
        cindex = concordance_index_censored(
            y['event'],
            y['time'],
            pred
        )[0]
        return cindex

    def cindex_scorer_xgb(self, estimator, X, y):
        pred = estimator.predict(X)
        event = y > 0
        time = np.abs(y)

        cindex = concordance_index_censored(
            event,
            time,
            pred
        )[0]
        return cindex

    def get_Coxnet_alphas(self, X_train_drop, y_train_surv):
        imputer = self.imputers['MICE']
        X_train_drop_imp = imputer.fit_transform(X_train_drop)
        X_train_drop_imp = pd.DataFrame(
            X_train_drop_imp,
            columns = X_train_drop.columns,
            index = X_train_drop.index
        )

        scaler = self.scalers['standard']
        X_train_drop_imp_scale = scaler.fit_transform(X_train_drop_imp)
        X_train_drop_imp_scale = pd.DataFrame(
            X_train_drop_imp_scale,
            columns = X_train_drop_imp.columns,
            index = X_train_drop_imp.index
        )

        # use the entire trainning set to generate the alpha path (determine the best range)
        cox_path = CoxnetSurvivalAnalysis(
            l1_ratio = 1.0,          # LASSO
            n_alphas = 100,    # automatic find alpha_max based on X and y, then generating alpha path.
            alpha_min_ratio = 0.01, 
            max_iter = 100000
        )

        # use X_train_drop_imp_scale only for generating the best range of alpha
        cox_path.fit(X_train_drop_imp_scale, y_train_surv) 
        alphas_Coxnet = cox_path.alphas_
        self.alphas_Coxnet = alphas_Coxnet
        return alphas_Coxnet

    def get_best_alpha_icv(self, l1_ratio, alphas_Coxnet, X_train_drop, y_train_surv):
        #cols_lab = [cl for cl in X_train_drop.columns if cl.endswith(("_max", "_min"))]
        #cols_con = cols_lab + ['los', 'age', 'BMI']
         
        event = y_train_surv['event']  # or event = y_train
        #groups = pd.factorize(X_train_drop.index)[0]
        skf = StratifiedKFold(n_splits = 5, shuffle = True, random_state = 888)  #888

        cv_cindex = np.zeros((len(alphas_Coxnet), 5))
        for fold, (train_idx, test_idx) in enumerate(skf.split(X_train_drop, event)):
            X_train_fd = X_train_drop.iloc[train_idx]
            X_test_fd = X_train_drop.iloc[test_idx]  # CV on the X_train
            y_train_fd = y_train_surv[train_idx]
            y_test_fd = y_train_surv[test_idx]

            X_train_fd_imp_scale, X_test_fd_imp_scale = self.get_preproc_split(X_train_fd, X_test_fd)

            model = CoxnetSurvivalAnalysis(
                l1_ratio = l1_ratio,
                alphas = alphas_Coxnet,   # pre-determine the alpha path
                max_iter = 100000
            )
            model.fit(X_train_fd_imp_scale, y_train_fd)

            for i_alpha, alpha in enumerate(alphas_Coxnet):
                risk_score = model.predict(X_test_fd_imp_scale, alpha = alpha)
                cindex = concordance_index_censored(
                    y_test_fd['event'],
                    y_test_fd['time'],
                    risk_score
                )[0]
                
                cv_cindex[i_alpha, fold] = cindex

        mean_cindex = cv_cindex.mean(axis = 1)
        best_idx = np.argmax(mean_cindex)
        best_alpha = alphas_Coxnet[best_idx]
        best_cindex = mean_cindex[best_idx]

      #  print(f"{l1_ratio}: Best alpha:", best_alpha, "\n")
      #  print(f"{l1_ratio}: Best mean CV C-index:", best_cindex, "\n")
        return best_alpha, best_cindex

    def get_Coxnet_best_params(self, alphas_Coxnet, X_train_drop, y_train_surv):
        result_alpha = []
        param_l1_ratio = [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]

        for l1_ratio in param_l1_ratio:
            best_alpha, best_cindex = self.get_best_alpha_icv(l1_ratio, alphas_Coxnet, X_train_drop, y_train_surv)
            result_alpha.append([l1_ratio, best_alpha, best_cindex])

        df_Coxnet_result = pd.DataFrame(
            result_alpha,
            columns = ['l1_ratio', 'best_alpha', 'best_cindex']
        )

        best_result = df_Coxnet_result.loc[df_Coxnet_result['best_cindex'].idxmax()]
        best_l1_ratio_cv = best_result["l1_ratio"]
        best_alpha_cv = best_result["best_alpha"]
        best_cindex_cv= best_result["best_cindex"]
        return best_l1_ratio_cv, best_alpha_cv, best_cindex_cv

    def get_Coxnet_fit_pred(self, X_train_drop_imp_scale, y_train_surv, X_test_drop_imp_scale, y_test_surv, best_l1_ratio_cv, best_alpha_cv, fit_baseline = True):
        model_Coxnet = CoxnetSurvivalAnalysis(
            l1_ratio = best_l1_ratio_cv,
            alphas = [best_alpha_cv],
            max_iter = 100000,
            fit_baseline_model = fit_baseline
        )
        model_Coxnet.fit(X_train_drop_imp_scale, y_train_surv)

        coef = model_Coxnet.coef_.ravel()
        selected_features = X_train_drop_imp_scale.columns[coef != 0].tolist()

        risk_score = model_Coxnet.predict(X_test_drop_imp_scale, alpha = best_alpha_cv)
        cindex = concordance_index_censored(
            y_test_surv['event'],
            y_test_surv['time'],
            risk_score
        )[0]
        return model_Coxnet, selected_features, risk_score, cindex

    def bootstrap_cindex_ci(self, y_test_surv, risk_score, n_bootstrap, confidence_level):
        event = y_test_surv['event']
        time = y_test_surv['time']

        idx_deceased, idx_censored = np.where(event == 1)[0], np.where(event == 0)[0]
        n_deceased = len(idx_deceased)
        n_censored = len(idx_censored)

        random_state = 105
        rng = np.random.default_rng(random_state)

        cindex_boot_all = []
        for _ in range(n_bootstrap):
            idx_deceased_boot = rng.choice(idx_deceased, size = n_deceased, replace = True)
            idx_censored_boot = rng.choice(idx_censored, size = n_censored, replace = True)
            idx_boot = np.concatenate([idx_deceased_boot, idx_censored_boot])

            cindex_boot = concordance_index_censored(
                event[idx_boot],
                time[idx_boot],
                risk_score[idx_boot]
            )[0]
            cindex_boot_all.append(cindex_boot)

        cindex_boot_all = np.asarray(cindex_boot_all)
        alpha = 1 - confidence_level  
        lower = np.percentile(
            cindex_boot_all, 100 * alpha / 2
        )
        upper = np.percentile(
            cindex_boot_all, 100 * (1 - alpha / 2)
        )
        cindex = concordance_index_censored(
            event,
            time,
            risk_score
        )[0]
        return cindex, lower, upper

    def bootstrap_tAUC_ci(self, times, y_train_surv, y_test_surv, risk_score, n_bootstrap, confidence_level):
        event = y_test_surv['event']

        idx_deceased, idx_censored = np.where(event == 1)[0], np.where(event == 0)[0]
        n_deceased = len(idx_deceased)
        n_censored = len(idx_censored)

        random_state = 105
        rng = np.random.default_rng(random_state)

        n_success_boot = 0
        n_bad_boot = 0
        auc_boot_all = []
        #for _ in range(n_bootstrap):
        while n_success_boot < n_bootstrap:
            idx_deceased_boot = rng.choice(idx_deceased, size = n_deceased, replace = True)
            idx_censored_boot = rng.choice(idx_censored, size = n_censored, replace = True)
            idx_boot = np.concatenate([idx_deceased_boot, idx_censored_boot])

            y_boot = y_test_surv[idx_boot]
            if not (y_boot['time'].min() <= times < y_boot['time'].max()):
                n_bad_boot += 1
                continue

            n_success_boot += 1
            auc_boot, _ = cumulative_dynamic_auc(
                y_train_surv,     # for held-out test set
                y_test_surv[idx_boot],
                risk_score[idx_boot],
                times
            )
            auc_boot_all.append(auc_boot[0])

        auc_boot_all = np.asarray(auc_boot_all)

        alpha = 1 - confidence_level  
        lower = np.percentile(
            auc_boot_all, 100 * alpha / 2
        )
        upper = np.percentile(
            auc_boot_all, 100 * (1 - alpha / 2)
        )
        tAUC, _ = cumulative_dynamic_auc(
                y_train_surv,
                y_test_surv,
                risk_score,
                times
            )
        print(f"{n_bad_boot} bootstrap samples failed when calculating tAUC ci")
        return tAUC, lower, upper

    def eval_discrimination(self, y_train_surv, y_test_surv, risk_score, n_bootstrap, confidence_level, years):
        cindex, cindex_lower, cindex_upper = self.bootstrap_cindex_ci(y_test_surv, risk_score, n_bootstrap, confidence_level)
        times = np.array(years) * 365.25
        tAUC_all = []
        for t in times:
            tAUC, tAUC_lower, tAUC_upper= self.bootstrap_tAUC_ci(t, y_train_surv, y_test_surv, risk_score, n_bootstrap, confidence_level)
            tAUC_all.append([t/365.25, tAUC, tAUC_lower, tAUC_upper])
        tAUC_all = pd.DataFrame(tAUC_all, columns = ['year', 'tAUC', 'tAUC_lower', 'tAUC_upper'])
        cindex_all = pd.DataFrame([[cindex, cindex_lower, cindex_upper]], columns = ['cindex', 'cindex_lower', 'cindex_upper'])
        return cindex_all, tAUC_all

    def eval_discrimination_noci(self, y_train_surv, y_test_surv, risk_score, years):
        event = y_test_surv['event']
        time = y_test_surv['time']

        cindex = concordance_index_censored(
            event,
            time,
            risk_score
        )[0]

        times = np.array(years) * 365.25
        tAUC_all = []
        for t in times:
            tAUC, _ = cumulative_dynamic_auc(
                        y_train_surv,
                        y_test_surv,
                        risk_score,
                        t
                    )
            tAUC_all.append([t/365.25, tAUC[0]])
        tAUC_all = pd.DataFrame(tAUC_all, columns = ['year', 'tAUC'])
        return cindex, tAUC_all

    def get_brier_score(self, model_fit, X, y_train_surv, y_test_surv, years, eval = True):
        times = np.array(years) * 365.25
        surv_funcs = model_fit.predict_survival_function(X)   # attention, model.predict_survival_function will perfome all pipeline including preprocess

        if isinstance(surv_funcs, pd.DataFrame):   # lifeline survival
            surv_prob_original = np.vstack([
                surv_funcs.loc[surv_funcs.index <= t].iloc[-1].values
                if (surv_funcs.index <= t).any()
                else np.ones(surv_funcs.shape[1])
                for t in times
            ]).T
        else:   # scikit-survival
            surv_prob_original = np.column_stack([
                np.array([fn(t) for fn in surv_funcs])
                for t in times
            ])

        if eval:
            times, brier_scores  = brier_score(
                            y_train_surv,
                            y_test_surv,
                            surv_prob_original,
                            times = times
                        )
            brier_score_df = pd.DataFrame({
                "year": times / 365.25,
                "brier score": brier_scores
            })
        else:
            brier_score_df= 888
        return brier_score_df, surv_prob_original

    def get_ibs(self, model_fit, X, y_train_surv, y_test_surv, year_max, n_timepoints, eval = True):
        times_max = np.array(year_max) * 365.25
        times_min = max(
                y_train_surv["time"].min(),
                y_test_surv["time"].min()
            ) + 1e-5
        times_max_supported = min(
                times_max,
                y_train_surv["time"].max(),
                y_test_surv["time"].max()
            ) - 1e-5
        
        if times_min >= times_max_supported:
            raise ValueError("Insufficient follow-up time range to calculate IBS.")
        
        times = np.linspace(times_min, times_max_supported, n_timepoints)
        surv_funcs = model_fit.predict_survival_function(X)   # attention, model.predict_survival_function will perfome all pipeline including preprocess

        if isinstance(surv_funcs, pd.DataFrame):
            surv_prob_original = np.vstack([
                surv_funcs.loc[surv_funcs.index <= t].iloc[-1].values
                if (surv_funcs.index <= t).any()
                else np.ones(surv_funcs.shape[1])
                for t in times
            ]).T
        else:
            surv_prob_original = np.vstack([
                fn(times) for fn in surv_funcs
            ])

        if eval:
            ibs  = integrated_brier_score(
                            y_train_surv,
                            y_test_surv,
                            surv_prob_original,
                            times = times
                        )
        else:
            ibs = 888
        return ibs, surv_prob_original

    def reduce_features_LASSO(self, X_train_drop, y_train_surv):
        alphas_Coxnet = self.get_Coxnet_alphas(X_train_drop, y_train_surv)
        l1_ratio = 1  # LASSO
        best_alpha_cv, best_cindex = self.get_best_alpha_icv(l1_ratio, alphas_Coxnet, X_train_drop, y_train_surv)
        imputer, scaler, X_train_drop_imp_scale = self.get_preproc(X_train_drop)
        best_l1_ratio_cv = 1  # LASSO
        # no need for baseline hazard function, and no need to predict when using Cox-LASSO to select features
        #model_fit, selected_features, risk_score, cindex = self.get_Coxnet_fit_pred(X_train_drop_imp_scale, y_train_surv, best_l1_ratio_cv, best_alpha_cv, fit_baseline = False)
        model_Coxnet = CoxnetSurvivalAnalysis(
        l1_ratio = best_l1_ratio_cv,
        alphas = [best_alpha_cv],
        max_iter = 100000,
        fit_baseline_model = False
       )
        model_Coxnet.fit(X_train_drop_imp_scale, y_train_surv)

        coef = model_Coxnet.coef_.ravel()
        selected_features = X_train_drop_imp_scale.columns[coef != 0].tolist()

        if len(selected_features) == 0:
            raise ValueError("LASSO selected 0 features")
        return best_alpha_cv, selected_features              

    def reduce_features_CoxPH_univariable(self, X_train, y_train, p_threshold=0.01):
        imputer, scaler, X_train_preproc = self.get_preproc(X_train)
        selected_features = []
        results = []

        for col in X_train_preproc.columns:
            df_cox = X_train_preproc[[col]].copy()
            df_cox["event"] = y_train["event"].astype(int)
            df_cox["time"] = y_train["time"].astype(float)

            if df_cox[col].nunique() <= 1:
                continue

            try:
                cph = CoxPHFitter()
                cph.fit(
                    df_cox,
                    duration_col="time",
                    event_col="event"
                )

                p = cph.summary.loc[col, "p"]

                results.append({
                    "feature": col,
                    "HR": cph.summary.loc[col, "exp(coef)"],
                    "p": p
                })

                if p < p_threshold:
                    selected_features.append(col)
            except Exception:
                continue

        results = pd.DataFrame(results)
        return selected_features, results

    def get_cali_curve(self, model, X, y_surv, eval_time, n_groups, type, pred_surv = None):
        if type == 0:
            surv_funcs = model.predict_survival_function(X)  # fit survival function for each patient
            pred_surv = np.array([
                fn(eval_time) for fn in surv_funcs
            ])
        pred_risk = 1.0 - pred_surv

        df_cali = pd.DataFrame({
            "pred_risk": pred_risk,
            "time": y_surv["time"],
            "event": y_surv["event"]
        })

        df_cali["group"] = pd.qcut(
            df_cali["pred_risk"],
            q = n_groups,
            labels = False,
            duplicates = "drop"
        )

        results = []
        for group, df_group in df_cali.groupby(
            "group",
            observed=True
        ):

            event = df_group["event"].astype(bool).to_numpy()
            time = df_group["time"].to_numpy()

            # Kaplan-Meier
            km_time, km_surv = kaplan_meier_estimator(
                event,
                time
            )

            # KM survival at eval_time
            idx = np.searchsorted(
                km_time,
                eval_time,
                side="right"
            ) - 1

            if idx >= 0:
                observed_risk = 1.0 - km_surv[idx]
            else:
                observed_risk = 0.0

            results.append({
                "group": int(group) + 1,
                "n": len(df_group),
                "predicted_risk": df_group["pred_risk"].mean(),
                "observed_risk": observed_risk
            })
        return pd.DataFrame(results),  pred_risk

    def runSurvML(self, model_name, k_inner, X_train_drop_tmp, y_train_surv, fs_type, age_type, k_inner_rep = None):
        if fs_type == 'lasso':
            best_alpha_cv, selected_features = self.reduce_features_LASSO(X_train_drop_tmp, y_train_surv)
        else:
            selected_features, results = self.reduce_features_CoxPH_univariable(X_train_drop_tmp, y_train_surv)

        if age_type == 1 and "Age" not in selected_features:
            selected_features = selected_features + ['Age']
        X_train_drop = X_train_drop_tmp[selected_features]

        event = y_train_surv['event']  #or event = y_train
        time = y_train_surv['time']

   # xbgwrapper can handle it now
   #    if model_name in ['XGBoostSurvival']:
   #         y_train_surv = np.where(event == 1, time, -time)

        #groups = pd.factorize(X_train_drop.index)[0]
        if k_inner_rep is None: 
            skf = StratifiedKFold(n_splits = k_inner, shuffle = True, random_state = 888)  #2027
        else:
            skf = RepeatedStratifiedKFold(n_splits = k_inner, n_repeats = k_inner_rep, random_state = 888)  # 2027
        skf_split = list(
            skf.split(X_train_drop, event)   
        )
        self.define_models()
        pipe = self.find_pipe(model_name)
        param_grid = self.find_param_grid(model_name)

      # xgbwrapper can handle it now
      #  if model_name in ['XGBoostSurvival']:
      #      cindex = survML.cindex_scorer_xgb  # without ()
      #  else:
        cindex = self.cindex_scorer  # without ()

        grid = GridSearchCV(pipe, param_grid = param_grid, cv = skf_split, scoring = cindex,
                verbose = 0, return_train_score = True, n_jobs = -1)
        grid.fit(X_train_drop, y_train_surv)   
        best_model = grid.best_estimator_
        #best_params = grid.best_params_
        print("Best parameters:", grid.best_params_)
       # print("Best CV C-index:", grid.best_score_)
        return grid, best_model, X_train_drop, selected_features

    def get_SHAP(self, X_train_drop, model):
        def predict_risk_score(X):
            if not isinstance(X, pd.DataFrame):
                X = pd.DataFrame(X, columns = X_explain.columns)
            return model.predict(X)

        max_samples = X_train_drop.shape[0]

        X_explain = X_train_drop.copy()
        X_background = shap.sample(
            X_explain,
            nsamples = max_samples,
            random_state=42
        )
        masker = shap.maskers.Independent(
            X_background,
            max_samples = max_samples
        )
        explainer = shap.PermutationExplainer(
            predict_risk_score,
            masker,
        )

        p = X_explain.shape[1]
        max_evals = 2 * p + 1

        shap_values = explainer(
            X_explain,
            max_evals = max_evals
        )

        # shap.plots.beeswarm(shap_values)
        # shap.plots.bar(shap_values)
        return shap_values

    def get_icu_score_fit_pred(self, df_scores, score_name, train_idx, y_train, test_idx):
        X_train = df_scores[[score_name]].iloc[train_idx]  # no missing values for scores
        X_val = df_scores[[score_name]].iloc[test_idx]

        model_cox = CoxPHSurvivalAnalysis()
        model_cox.fit(X_train, y_train)

        risk_score = model_cox.predict(X_val)
        return model_cox, risk_score

    def run_nestedCV(self, df_feature_wide_final, model_name, k_outer, k_inner, k_inner_rep, seed, df_phecodes_sel, n_deceased_thre, ci_type, fs_type, age_type):
        # one-hot encoding for category variables; drop one category as reference for CoxPH
        df_feature_wide_onehot = self.onehot_encoder(df_feature_wide_final, model_name)
        X, y_surv = self.get_X_y(df_feature_wide_onehot)   # Surv.array structure

        cols_phecodes = df_phecodes_sel['phecode_new'].unique().tolist()
        cols_phecodes[cols_phecodes.index('Chronic renal failure [CKD]')] = 'Chronic renal failure'
        cols_X_phecodes = [cl for cl in X.columns if cl in cols_phecodes]

        rare_phecodes = X[cols_X_phecodes].sum().loc[lambda x: x <= n_deceased_thre].index.tolist()
        X.drop(columns = rare_phecodes, inplace = True)

        corr_thr = 0.8
        high_corr_pairs = self.cal_corr_matrix(X, corr_thr)
        list_feature_drop = ['Bone marrow or stem cell transplant', 
                             'Cancer of other lymphoid, histiocytic tissue',
                             'Hematocrit',
                             'los'] 
        X_drop_tmp = self.drop_feature_corr(X, list_feature_drop)    

        # X_drop_tmp: drop high multi-collinearity features
        # X_drop: drop features through Cox-LASSO

        event = y_surv['event']  
        time = y_surv['time']

        skf = StratifiedKFold(n_splits = k_outer, shuffle = True, random_state = seed)

        cindex_all = []
        tAUC_all = []
        brier_score_all = []
        ibs_all = []
        surv_prob_all = []
        test_idx_all = []
        for fold, (train_idx, test_idx) in enumerate(skf.split(X_drop_tmp, event)):
            X_tr_fold = X_drop_tmp.iloc[train_idx]
            X_val_fold = X_drop_tmp.iloc[test_idx]
            y_tr_fold = y_surv[train_idx]
            y_val_fold = y_surv[test_idx]

            if model_name in ['Coxnet']:
                if fs_type == 'lasso':
                    best_alpha_cv, selected_features = self.reduce_features_LASSO(X_tr_fold, y_tr_fold)
                else:
                    selected_features, results = self.reduce_features_CoxPH_univariable(X_tr_fold, y_tr_fold)
                
                if age_type == 1 and "Age" not in selected_features:
                    selected_features = selected_features + ['Age']
                X_tr_fold_drop = X_tr_fold[selected_features]
                X_val_fold_drop = X_val_fold[selected_features]
                
                alphas_Coxnet = self.get_Coxnet_alphas(X_tr_fold_drop, y_tr_fold)
                best_l1_ratio_cv, best_alpha_cv, best_cindex_cv = self.get_Coxnet_best_params(alphas_Coxnet, X_tr_fold_drop, y_tr_fold)
                imputer, scaler, X_tr_fold_drop_imp_scale = self.get_preproc(X_tr_fold_drop)

                X_val_fold_drop_imp = imputer.transform(X_val_fold_drop)
                X_val_fold_drop_imp_scale = scaler.transform(X_val_fold_drop_imp)
                X_val_fold_drop_imp_scale = pd.DataFrame(
                    X_val_fold_drop_imp_scale,
                    columns = X_val_fold_drop.columns,
                    index = X_val_fold_drop.index
                )
                best_model_fold, selected_features, risk_score_fold, cindex = self.get_Coxnet_fit_pred(X_tr_fold_drop_imp_scale, y_tr_fold, X_val_fold_drop_imp_scale, y_val_fold, best_l1_ratio_cv, best_alpha_cv)
                grid_model_fold = None
            elif model_name in ['sapsii', 'apsiii', 'oasis', 'sofa']:
                df_scores = pd.read_csv(os.path.join(args.path_project, "Data", "df_scores.csv"))
                best_model_fold, risk_score_fold = self.get_icu_score_fit_pred(df_scores, model_name, train_idx, y_tr_fold, test_idx)
                X_val_fold_drop = df_scores[[model_name]].iloc[test_idx]
                selected_features = [model_name]
                grid_model_fold = None
            else:
                grid_model_fold, best_model_fold, X_tr_drop_fold, selected_features = self.runSurvML(model_name, k_inner, X_tr_fold, y_tr_fold, fs_type, age_type, k_inner_rep)
                X_val_fold_drop = X_val_fold[selected_features]
                risk_score_fold = best_model_fold.predict(X_val_fold_drop)

            years_list = [1, 3, 5, 7]
            y_max = years_list[-1]
            #ci_type = 1

            # years range should be dynamiclly determined based no held-out test
            t_min, t_max = y_val_fold['time'].min(), y_val_fold['time'].max()
            years = [y for y in years_list if t_min <= y * 365.25 < t_max]
            year_max = min(y_max, t_max / 365.25 - 1e-6)   # the maximum is 7 years (though the largest may exceed 7). 10 years would cause errors in bootstrap
                    
            n_bootstrap = 1000
            confidence_level = 0.95
            if ci_type == 1:
                cindex, tAUC = self.eval_discrimination(y_tr_fold, y_val_fold, risk_score_fold, n_bootstrap, confidence_level, years)
                tAUC['tAUC'] = tAUC['tAUC'].str[0].astype(float)
            else:
                cindex, tAUC = self.eval_discrimination_noci(y_tr_fold, y_val_fold, risk_score_fold, years)

            if model_name in ['Coxnet']:
                brier_score_df, surv_prob = self.get_brier_score(best_model_fold, X_val_fold_drop_imp_scale, y_tr_fold, y_val_fold, years)
                n_timepoints = 100
                ibs, _ = self.get_ibs(best_model_fold, X_val_fold_drop_imp_scale, y_tr_fold, y_val_fold, year_max, n_timepoints)
                X_val_fold_save = X_val_fold_drop_imp_scale.copy()
            else:
                brier_score_df, surv_prob = self.get_brier_score(best_model_fold, X_val_fold_drop, y_tr_fold, y_val_fold, years)
                n_timepoints = 100
                ibs, _ = self.get_ibs(best_model_fold, X_val_fold_drop, y_tr_fold, y_val_fold, year_max, n_timepoints)
                X_val_fold_save = X_val_fold_drop.copy()

            cindex_all.append(cindex)
            tAUC_all.append(tAUC)
            brier_score_all.append(brier_score_df)
            ibs_all.append(ibs)
            surv_prob_all.append(surv_prob)
            test_idx_all.append(test_idx)

            # Store all variables required for future evaluation
            fold_package = {
                # Model information
                'model_name': model_name,
                'fold': fold,
                'best_model': best_model_fold,
                'grid_model': grid_model_fold,
                'selected_features': selected_features,

                # Preprocessing
                #'imputer': imputer,
                #'scaler': scaler,

                # Data indices
                'train_idx': train_idx,
                'test_idx': test_idx,

                # Survival outcomes
                'y_tr_fold': y_tr_fold,
                'y_val_fold': y_val_fold,

                # Evaluation input
                'X_val_fold': X_val_fold_save,

                # Predictions
                'risk_score_fold': risk_score_fold,
                'surv_prob_fold': surv_prob,

                # Evaluation time points
                'years': years,
                'year_max': year_max,

                # Evaluation metrics
                'cindex': cindex,
                'tAUC': tAUC,
                'brier_score': brier_score_df,
                'ibs': ibs
            }

            # Save each outer fold separately
            path_fold = os.path.join(
                args.path_save,
                args.model_name, f"outer_{args.k_outer_rep}rep_{args.k_outer}_inner_{args.k_inner_rep}rep_{args.k_inner}",
                f"fold_{fold + 1}.pkl"
            )
            os.makedirs(os.path.dirname(path_fold), exist_ok=True)
            joblib.dump(fold_package, path_fold, compress=3)

        if ci_type == 1:
            cindex_all = pd.concat(cindex_all, ignore_index=True)
            tAUC_all = pd.concat(tAUC_all, ignore_index=True)
            brier_score_all = pd.concat(brier_score_all, ignore_index=True)
            ibs_all = np.array(ibs_all)
        return cindex_all, tAUC_all, brier_score_all, ibs_all, surv_prob_all, test_idx_all, high_corr_pairs

    def run_repeated_nestedCV(self, df_feature_wide_final, model_name, k_outer, k_outer_rep, k_inner, k_inner_rep, seed_base, df_phecodes_sel, n_deceased_thre, ci_type, fs_type, age_type):
        cindex_list, tAUC_list, brier_list, ibs_list = [], [], [], []
        for rep in range(k_outer_rep):
            seed = seed_base + rep
            cindex_all, tAUC_all, brier_score_all, ibs_all, surv_prob_all, test_idx_all, high_corr_pairs = self.run_nestedCV(
                df_feature_wide_final, model_name, k_outer, k_inner, k_inner_rep, seed, df_phecodes_sel, n_deceased_thre, ci_type, fs_type, age_type
            )

            cindex_list.append(cindex_all)
            tAUC_list.append(tAUC_all)
            brier_list.append(brier_score_all)
            ibs_list.append(ibs_all)
        return cindex_list, tAUC_list, brier_list, ibs_list

    def get_eval_avg(self, cindex_all, tAUC_all, brier_score_all, ibs_all):
        cindex_avg = cindex_all.mean().to_frame().T
        tAUC_avg = (
            tAUC_all
            .groupby('year')
            .mean()
            .reset_index()
        )
        brier_score_avg = (
            brier_score_all
            .groupby('year')
            .mean()
            .reset_index()
        )
        ibs_avg = np.mean(ibs_all)
        return cindex_avg, tAUC_avg, brier_score_avg, ibs_avg


#%%
def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path_project", type = str)
    parser.add_argument("--path_save", type = str)
    parser.add_argument("--model_name", type = str)
    parser.add_argument("--k_outer", type = int)
    parser.add_argument("--k_outer_rep", type = int, default = None)
    parser.add_argument("--k_inner", type = int)
    parser.add_argument("--k_inner_rep", type = int, default = None)
    parser.add_argument("--seed", type = int)
    parser.add_argument("--n_deceased_thre", type = int)
    parser.add_argument("--ci_type", type = int)
    parser.add_argument("--run_final", type = int)
    parser.add_argument("--fs_type", type = str)
    parser.add_argument("--age_type", type = int)

    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args= parse_arguments()

    df_feature_wide_final = pd.read_csv(os.path.join(args.path_project, "Data", "df_feature_wide_final.csv"))
    df_phecodes_sel = pd.read_csv(os.path.join(args.path_project, "Data", "df_phecodes_sel_manual_FINAL.csv"))

    df_feature_NAProb = (
        df_feature_wide_final
        .isna()
        .mean()
        .reset_index(name = "NAProb")
        .rename(columns = {'index':'feature'})
    )
    cols_drop = df_feature_NAProb[df_feature_NAProb['NAProb'] > 0.4]['feature'].unique()

    # []< are not allowed
    df_feature_wide_final.rename(columns = {'Chronic renal failure [CKD]' : 'Chronic renal failure'}, inplace = True)
    df_feature_wide_final.drop(columns = 'discharge_to_skilled_care', inplace = True)
    df_feature_wide_final.drop(columns = 'Leukemia', inplace = True)
    df_feature_wide_final.drop(columns = 'Alcohol dependence or abuse', inplace = True)
    df_feature_wide_final.drop(columns = cols_drop, inplace = True)
    df_feature_wide_final.rename(columns = {'gcs_total': 'GCS'}, inplace = True)
    df_feature_wide_final.rename(columns = {'CCI': 'CCI score'}, inplace = True)
    df_feature_wide_final.rename(columns = {'age': 'Age'}, inplace = True)
    df_feature_wide_final.rename(columns = {'heart failure': 'Heart failure'}, inplace = True)
    df_feature_wide_final.rename(columns = {'hos': 'Hospital LOS'}, inplace = True)
    df_feature_wide_final.rename(columns = {"Cerebral infarction / hemorrhage / edma": "Cerebral infarction, hemorrhage, or edema"}, inplace = True)

    if args.run_final == 0:
        survML = SurvivalML(df_feature_wide_final)
        if args.k_outer_rep is None:
            cindex_all, tAUC_all, brier_score_all, ibs_all, surv_prob_all, test_idx_all, high_corr_pairs= survML.run_nestedCV(df_feature_wide_final, args.model_name, 
                                                                                            args.k_outer, args.k_inner, args.k_inner_rep, 
                                                                                            args.seed, df_phecodes_sel, args.n_deceased_thre, args.ci_type,
                                                                                            args.fs_type, args.age_type)
        else:
            cindex_all, tAUC_all, brier_score_all, ibs_all = survML.run_repeated_nestedCV(df_feature_wide_final, args.model_name, 
                                                                                        args.k_outer, args.k_outer_rep, args.k_inner, args.k_inner_rep, 
                                                                                        args.seed, df_phecodes_sel, args.n_deceased_thre, args.ci_type,
                                                                                        args.fs_type, args.age_type)

        path_save_t = os.path.join(args.path_save, args.model_name, f"outer_{args.k_outer_rep}rep_{args.k_outer}_inner_{args.k_inner_rep}rep_{args.k_inner}")
        os.makedirs(path_save_t, exist_ok = True)
        with open(os.path.join(path_save_t, "cindex_all.pkl"), 'wb') as f:
            pickle.dump(cindex_all, f)

        with open(os.path.join(path_save_t, "tAUC_all.pkl"), 'wb') as f:
            pickle.dump(tAUC_all, f)

        with open(os.path.join(path_save_t, "brier_score_all.pkl"), 'wb') as f:
            pickle.dump(brier_score_all, f)

        with open(os.path.join(path_save_t, "ibs_all.pkl"), 'wb') as f:
            pickle.dump(ibs_all, f)

        with open(os.path.join(path_save_t, "surv_prob_all.pkl"), 'wb') as f:
            pickle.dump(surv_prob_all, f)

        with open(os.path.join(path_save_t, "test_idx_all.pkl"), 'wb') as f:
            pickle.dump(test_idx_all, f)
    else:
        survML = SurvivalML(df_feature_wide_final)
        # one-hot encoding for category variables; drop one category as reference for CoxPH
        df_feature_wide_onehot = survML.onehot_encoder(df_feature_wide_final, args.model_name)
        X, y_surv = survML.get_X_y(df_feature_wide_onehot)   # Surv.array structure

        cols_phecodes = df_phecodes_sel['phecode_new'].unique().tolist()
        cols_phecodes[cols_phecodes.index('Chronic renal failure [CKD]')] = 'Chronic renal failure'
        cols_phecodes[cols_phecodes.index('heart failure')] = 'Heart failure'
        cols_phecodes[cols_phecodes.index("Cerebral infarction / hemorrhage / edma")] = "Cerebral infarction, hemorrhage, or edema"

        cols_X_phecodes = [cl for cl in X.columns if cl in cols_phecodes]

        rare_phecodes = X[cols_X_phecodes].sum().loc[lambda x: x <= args.n_deceased_thre].index.tolist()
        X.drop(columns = rare_phecodes, inplace = True)

        corr_thr = 0.8
        high_corr_pairs = survML.cal_corr_matrix(X, corr_thr)
        list_feature_drop = ['Bone marrow or stem cell transplant', 
                             'Cancer of other lymphoid, histiocytic tissue',
                             'Hematocrit'] 
        X_drop_tmp = survML.drop_feature_corr(X, list_feature_drop)   

        if args.model_name in ['Coxnet']:
            if args.fs_type == 'lasso':
                best_alpha_cv, selected_features = survML.reduce_features_LASSO(X_drop_tmp, y_surv)
            else:
                selected_features, results = survML.reduce_features_CoxPH_univariable(X_drop_tmp, y_surv)

            if args.age_type == 1 and "Age" not in selected_features:
                selected_features = selected_features + ['Age']
            X_tr = X_drop_tmp[selected_features]
            X_val = X_drop_tmp[selected_features]   
            
            alphas_Coxnet = survML.get_Coxnet_alphas(X_tr, y_surv)
            best_l1_ratio_cv, best_alpha_cv, best_cindex_cv = survML.get_Coxnet_best_params(alphas_Coxnet, X_tr, y_surv)
            imputer, scaler, X_tr_LASSO_imp_scale = survML.get_preproc(X_tr)

            X_val_imp = imputer.transform(X_val)
            X_val_imp_scale = scaler.transform(X_val_imp)
            X_val_imp_scale = pd.DataFrame(
                X_val_imp_scale,
                columns = X_val.columns,
                index = X_val.index
            )
            best_model, selected_features, risk_score, cindex = survML.get_Coxnet_fit_pred(X_tr_LASSO_imp_scale, y_surv, X_val_imp_scale, y_surv, best_l1_ratio_cv, best_alpha_cv)
            grid_model = None
        else:
            grid_model, best_model, X_tr_LASSO_imp_scale, selected_features = survML.runSurvML(args.model_name, args.k_inner, X_drop_tmp, y_surv, args.fs_type, args.age_type, args.k_inner_rep)
        
        path_save_t = os.path.join(args.path_save, args.model_name, f"outer_{args.k_outer_rep}rep_{args.k_outer}_inner_{args.k_inner_rep}rep_{args.k_inner}")
        os.makedirs(path_save_t, exist_ok = True)
        joblib.dump(best_model, os.path.join(path_save_t, "best_model.pkl"))
        joblib.dump(grid_model, os.path.join(path_save_t, "grid_model.pkl"))
        X_tr_LASSO_imp_scale.to_csv(os.path.join(path_save_t, "X_tr_LASSO_imp_scale.csv"), index = False)

        shap_values = survML.get_SHAP(X_tr_LASSO_imp_scale, best_model)
        with open(os.path.join(path_save_t, "shap_values.pkl"), 'wb') as f:
            pickle.dump(shap_values, f)
