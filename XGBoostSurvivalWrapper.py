# written by Liangying, 10/08/2026
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.base import BaseEstimator, RegressorMixin
from sksurv.linear_model.coxph import BreslowEstimator

class XGBoostSurvivalWrapper(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        objective="survival:cox",
        eval_metric="cox-nloglik",
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        subsample=1.0,
        colsample_bytree=1.0,
        min_child_weight=1.0, 
        reg_alpha=0.0,
        reg_lambda=1.0,
        tree_method="hist",
        random_state=None,
    ):
        self.objective = objective
        self.eval_metric = eval_metric
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.min_child_weight = min_child_weight
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.tree_method = tree_method
        self.random_state = random_state

    def fit(self, X, y):
        event = y["event"].astype(bool)
        time = y["time"].astype(float)
        
        # XGBoost Cox convention:
        # positive time = event; negative time = censored
        y_xgb = np.where(event, time, -time)

        self.model_ = xgb.XGBRegressor(
            objective=self.objective,
            eval_metric=self.eval_metric,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            min_child_weight=self.min_child_weight,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            tree_method=self.tree_method,
            random_state=self.random_state
        )

        self.model_.fit(X, y_xgb)

        # Save training information for lazy baseline estimation
        self.event = event
        self.time = time

        self.breslow_ = None
        lp = self.model_.predict(
            X,
            output_margin=True
        )
        self.lp = lp

        # to control value overflow issue
        #self.lp_offset_ = np.max(lp)
        #lp_centered = lp - self.lp_offset_

        # Estimate baseline cumulative hazard
        #self.breslow_ = BreslowEstimator()
        #self.breslow_.fit(lp, event, time)
        #self.breslow_.fit(lp_centered, event, time)

        # Evaluation grid for return_array=True
        self.unique_times_ = np.unique(time[event])
        return self 

    def predict(self, X):
        """Return log-risk score for risk ranking / C-index."""
        return self.model_.predict(
            X,
            output_margin=True
        )

    def predict_survival_function(
        self,
        X,
        return_array=False
    ):
        """Return predicted survival functions."""

        if self.breslow_ is None:
            self.breslow_ = BreslowEstimator()
            self.breslow_.fit(self.lp, self.event, self.time)

        lp = self.predict(X)
        surv_funcs = self.breslow_.get_survival_function(lp)

        #lp = self.predict(X)
        #lp_centered = lp - self.lp_offset_
        #surv_funcs = self.breslow_.get_survival_function(lp_centered)

        if return_array:
            return np.asarray([
                fn(self.unique_times_)
                for fn in surv_funcs
            ])

        return surv_funcs

    def __getstate__(self):
        """Serialize the XGBoost model using native JSON format."""
        state = self.__dict__.copy()

        if hasattr(self, "model_") and self.model_ is not None:
            booster = self.model_.get_booster()

            # Save Booster in native JSON format
            state["_booster_raw"] = bytes(
                booster.save_raw(raw_format="json")
            )

            # Avoid directly pickling XGBRegressor / Booster
            state["model_"] = None

        # Breslow estimator can be reconstructed from training data
        state["breslow_"] = None

        return state

    def __setstate__(self, state):
        """Restore XGBoost model from native JSON format."""

        booster_raw = state.pop("_booster_raw", None)

        self.__dict__.update(state)

        if booster_raw is not None:

            # Reconstruct the original XGBRegressor
            self.model_ = xgb.XGBRegressor(
                **self.get_params(deep=False)
            )

            # Restore Booster
            self.model_.load_model(bytearray(booster_raw))

        self.breslow_ = None
