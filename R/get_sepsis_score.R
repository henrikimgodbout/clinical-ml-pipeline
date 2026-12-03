#!/usr/bin/Rscript
# Team 7, submission 3.
# Blend of 4 small LightGBM models built with the course preprocessing recipe (one-hot categorical features,
# iteratively imputed numeric features, shock index = HR / systolic BP), trained on the training set only.
# Each member is low-capacity (12-55 boosting rounds, small trees, bagged) to limit overtraining.
# Member scores are standardised and averaged in logit space (weights 0.5 / 0.167 / 0.167 / 0.167), then
# Platt-calibrated; calibration and threshold were chosen on out-of-fold predictions on the training set.
# Requires only the 'lightgbm' package. All boosters are stored as model strings inside MODEL_FILE,
# so only this .R file and the one .rds file are needed. Change MODEL_FILE if the .rds is moved.
MODEL_FILE <- "model/Team7_S3_model.rds"

load_sepsis_model <- function(){
  library(lightgbm)
  m <- readRDS(MODEL_FILE)
  for(i in seq_along(m$fm)) m$fm[[i]]$boosters <- lapply(m$fm[[i]]$models,function(s) lgb.load(model_str=s))
  m$thresh <- c(threshold=m$thresh)
  m
}

.t7_numeric <- function(d,feats){ X <- sapply(feats,function(n) suppressWarnings(as.numeric(as.character(d[[n]]))))
  if(is.null(dim(X))) X <- matrix(X,nrow=1,dimnames=list(NULL,feats)); X[!is.finite(X)] <- NA; X }
.t7_impute <- function(X,prep){ M <- is.na(X); Z <- X
  imp <- prep$imp; for(j in seq_len(ncol(Z))) Z[M[,j],j] <- imp$med[j]
  if(imp$type=='iter') for(it in 1:10) for(j in which(!vapply(imp$co,is.null,logical(1)))) if(any(M[,j])){
    A <- cbind(1,Z[,-j,drop=FALSE]); Z[M[,j],j] <- pmin(pmax(A[M[,j],,drop=FALSE]%*%imp$co[[j]],imp$lo[j]),imp$hi[j]) }
  Z }
.t7_design <- function(d,fm,m){ X <- .t7_impute(.t7_numeric(d,m$num_feats),fm$prep)
  oh <- do.call(cbind,lapply(m$cat_feats,function(f){ v <- as.character(d[[f]]); l <- fm$prep$lv[[f]]
    z <- sapply(seq_along(l),function(j) if(is.na(l[j])) as.numeric(is.na(v)) else as.numeric(!is.na(v) & v==l[j])); matrix(z,nrow=length(v)) }))
  x <- cbind(X,oh,X[,'hr_bpm_adm']/X[,'sysbp_mmhg_adm']); colnames(x) <- fm$colnames; storage.mode(x) <- 'double'; x }

get_sepsis_score <- function(data, myModel){
  m <- myModel; d <- as.data.frame(data); z <- 0
  for(i in seq_along(m$fm)){ fm <- m$fm[[i]]; x <- .t7_design(d,fm,m)
    r <- Reduce('+',lapply(fm$boosters,function(b) predict(b,x,type='raw')))/length(fm$boosters)
    z <- z+m$weights[i]*(r-m$std[[i]][1])/m$std[[i]][2] }
  p <- plogis(z); p <- pmin(pmax(p,1e-6),1-1e-6)
  probSepsis <- plogis(m$platt[1]+m$platt[2]*qlogis(p))
  label <- probSepsis >= m$thresh
  data.frame(probSepsis,label)
}
