rm(list = ls())

# List of packages to load
pkgs <- c(
  "haven", "forcats", "sf", "readxl", "writexl", "viridis", "purrr", "stringr",
  "stringi", "foreign", "modelsummary", "stargazer", "broom", "labelled",
  "psych", "factoextra", "mice", "fastDummies", "gridExtra", "unhcrthemes",
  "GPArotation", "Hmisc", "gt", "webshot2",  "tidyverse",
  "kableExtra",  "corrplot",  "naniar",  "VIM",  "car",  "rstatix",  "ggpubr",
  "broom",  "effectsize",  "scales",  "patchwork",  "gt",  "gtsummary",  "modelsummary"
)

# Install missing packages and load all packages
invisible(lapply(pkgs, function(pkg) {
  if (!require(pkg, character.only = TRUE, quietly = TRUE)) {
    install.packages(pkg, dependencies = TRUE)
    library(pkg, character.only = TRUE)
  }
}))

# ---- Load cleaned data ----
main <- read.csv("survey_data/main_cmr_01142026.csv")

hascol <- function(df, nm) rlang::has_name(df, nm)

to_bin <- function(x){
  if (is.logical(x)) return(as.integer(x))
  if (is.factor(x))  x <- as.character(x)
  if (is.character(x)){
    xl <- tolower(x)
    if (all(xl %in% c("yes","no","y","n","1","0","true","false","", NA))) {
      return(as.integer(xl %in% c("yes","y","1","true")))
    }
  }
  return(x) # numeric stays numeric
}

# -------- base selection (DHS/IWI-style core + assets) --------

main_WI <- main %>%
  select(
    # variables used after but not in the PCA
    any_of(c("start", "end","pop_groups","urban_bin","Region", "lat", "lon")),

    # WASH/energy/finance (binary or soon-to-be binary)
    any_of(c("Improved_dw","Improved_dw_final","electricity",
             "shared_san_facility","Improved_san","Clean_cookingfuel","HH_30a")),

    # Housing materials aggregated
    any_of(c("HH02_finished","HH03_finished","HH06_finished",
             "HH02_rudimentary","HH03_rudimentary","HH06_rudimentary",
             "HH02_natural","HH03_natural","HH06_natural")),

    # socio-economic items commonly available
    any_of(c("crowding_cat", "persons_per_room", # "House01",
             "agricultural_land_ha")),

    # Assets variables
    starts_with("Assets01"),
    starts_with("Assets02"),
    starts_with("Assets04")
  )

# Agricultural land: bin & dummy 
if (hascol(main_WI, "agricultural_land_ha")) {
  main_WI <- main_WI %>%
    mutate(land_bin = dplyr::case_when(
      is.na(agricultural_land_ha) ~ NA_character_,
      agricultural_land_ha == 0   ~ "0",
      agricultural_land_ha <= 5   ~ "1-5",
      agricultural_land_ha > 5   ~ "5+"
      
    )) %>%
    fastDummies::dummy_cols("land_bin", remove_first_dummy = TRUE, ignore_na = TRUE)
}

# We will exclude raw continuous variables such agricultural_land_ha
# after we’ve created their binned dummies to prevent skew domination.

raw_drop <- c("agricultural_land_ha")

raw_drop <- raw_drop[raw_drop %in% names(main_WI)]
if (length(raw_drop) > 0) main_WI <- main_WI %>% select(-all_of(raw_drop))

# -------- prepare PCA matrix --------

# Drop meta columns from PCA matrix
pca_df <- main_WI %>% select(-any_of(c("start", "end","pop_groups","urban_bin","Region","lat", "lon")))

# Coerce yes/no style to 1/0; keep numerics; then NA->0 as per DHS practice
pca_df <- pca_df %>% mutate(across(everything(), to_bin))
pca_df <- pca_df |> select(-land_bin)
pca_df <- pca_df %>% mutate(across(everything(), ~replace(., is.na(.), 0)))

# Drop exact-zero-variance variables
zero_var <- sapply(pca_df, function(v) sd(v, na.rm = TRUE) <= 0.01)

pca_df <- pca_df[, !zero_var, drop = FALSE]

# Filter ultra-rare / ultra-common binaries (stabilizes PC1)
is_bin <- sapply(pca_df, function(v) all(v %in% c(0,1)))
prev   <- sapply(pca_df[, is_bin, drop=FALSE], function(v) mean(v, na.rm = TRUE))
keep_bins <- names(prev)[prev >= 0.01 & prev <= 0.99]   # tweak thresholds if needed
pca_df <- bind_cols(
  pca_df[, !is_bin, drop=FALSE],
  pca_df[, keep_bins, drop=FALSE]
)

# PC1 proportion variance: 
#  tied scores: 1879 
# # score variables
# Calculate living_conditions_score
living_conditions_index = pca_df[,c('Improved_dw' , 'Improved_dw_final', 'electricity' , 
                          'Clean_cookingfuel', 'Improved_san')]
pca_df$living_conditions_score <- rowSums(living_conditions_index, na.rm = TRUE)

asset_score = pca_df |> select(starts_with("Assets"))
pca_df$asset_score = rowSums(asset_score, na.rm = TRUE)


# # quick check
# summary(pca_df$asset_count)
# hist(pca_df$asset_count, main="Distribution of asset counts", xlab="Asset count")
# PC1 proportion variance: 
#  tied scores: 1843

# -------- PCA (DHS/IWI-aligned) --------
# Use correlation matrix (covar = FALSE), mixed correlations, no rotation

# main_pca <- psych::principal(
#   pca_df,
#   nfactors = 1,
#   rotate   = "none",
#   covar    = FALSE,
#   cor      = "mixed",
#   scores   = TRUE
# )

main_pca <- principal(
  pca_df, 
  rotate = "varimax", 
  nfactors = 1, 
  covar = TRUE, 
  cor = "mixed",
  scores = TRUE
)

# Scores and diagnostics
pc1_scores <- as.numeric(main_pca$scores[,1])
prop_var   <- as.numeric(main_pca$Vaccounted["Proportion Var", 1])
eig1       <- as.numeric(main_pca$values[1])

cat(sprintf("PC1 proportion variance: %.2f%%\n", 100*prop_var))
# 25.51%

scores <- as.numeric(main_pca$scores[,1])
ties     <- sum(duplicated(round(scores, 4)))

cat(" tied scores:", ties, "\n")
# Attach back for export/analysis
wealth_index_cmr <- main_WI %>% 
  mutate(wealth_score = pc1_scores,
  living_conditions_score = pca_df$living_conditions_score,
  asset_score = pca_df$asset_score
)

# PC1 proportion variance: 25.51%
#  tied scores: 1879 

# Optional: normalize to 0–1 or 0–100 (NOT cross-country comparable unless harmonized)
# out$wealth_0_1   <- scales::rescale(out$wealth_score, to = c(0, 1))
#out$wealth_0_100 <- scales::rescale(out$wealth_score, to = c(0, 100))

# Quick view of drivers
# loadings <- sort(main_pca$loadings[,1], decreasing = TRUE)
# print(head(loadings, 10))
# print(tail(loadings, 10))

min_score_fds_asset_vars = min(wealth_index_cmr$wealth_score)
max_score_fds_asset_vars = max(wealth_index_cmr$wealth_score)
scale_value_denom_fds_cmr_asset_vars = max_score_fds_asset_vars + abs(min_score_fds_asset_vars)

wealth_index_cmr = wealth_index_cmr %>% 
  mutate(comscore = ((wealth_score + abs(min_score_fds_asset_vars))/ scale_value_denom_fds_cmr_asset_vars)*100,
  Group = 'FDS_CMR',
  Group = ifelse(Group=='FDS_CMR','FDS Cameroon', Group),
  pop_groups = ifelse(pop_groups == "host community member", 
                                   "Host community members", pop_groups),
  pop_groups = ifelse(pop_groups == "refugee", 
                                   "Refugees", pop_groups)

  )


res_5 = wealth_index_cmr |> filter(comscore<5)
res_7 = wealth_index_cmr |> filter(comscore<7)
length(res_5)
length(res_7)

ggplot(data = wealth_index_cmr, aes(x = "", y = comscore, fill=Group)) +
  scale_fill_viridis_d(option = "D") +
  geom_violin(alpha = 0.5, color = NA) +
  geom_boxplot(outlier.size = 1, color = "black", lwd = 1, alpha = 0.7, show.legend = FALSE) +
 scale_fill_manual(values = c("FDS Cameroon" = "#1184b1ff")) +
  facet_wrap(~ Group) + #, scales = "free_y") +
  ylab("Rescaled wealth index") +
  xlab("Survey") +
  theme_minimal() +
  unhcrthemes::theme_unhcr() +
  theme(legend.position = "none")

#write.csv(wealth_index_cmr, "aligned_data_wealth_index/main_WI_fds_assets_with_wealth_index_cmr_01142026.csv", row.names = FALSE)

mean_val <- mean(wealth_index_cmr$comscore, na.rm = TRUE)

ggplot(wealth_index_cmr, aes(x = comscore, fill = Group, color = Group)) +
  geom_density(alpha = 0.35, linewidth = 1) +
  geom_vline(xintercept = mean_val, linetype = "dashed", linewidth = 1) +
  annotate(
    "text",
    x = mean_val,
    y = Inf,
    label = paste0("Mean = ", round(mean_val, 2)),
    vjust = 1.5,
    hjust = -0.05,
    size = 4
  ) +
  scale_fill_manual(values = c("FDS Cameroon" = "#1184b1ff")) +
  scale_color_manual(values = c("FDS Cameroon" = "#1184b1ff")) +
  facet_wrap(~ Group) +
  labs(
    x = "Rescaled socioeconomic index (0-100)",
    y = "Density"
  ) +
  theme_minimal() +
  unhcrthemes::theme_unhcr() +
  theme(legend.position = "none")