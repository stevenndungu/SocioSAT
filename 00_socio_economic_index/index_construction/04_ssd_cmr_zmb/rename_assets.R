# Rename asset columns of an already cleaned data frame using asset_crosswalk.

source("wealthindex/0_fds_asset_harmonise.R")   # provides asset_crosswalk and livestock_groups

rename_assets <- function(df, country = c("ZMB", "SSD", "CMR"), crosswalk = asset_crosswalk) {
  country <- match.arg(country)
  cw  <- crosswalk[!is.na(crosswalk[[country]]), ]
  old <- cw[[country]]
  new <- cw$harmonised

  # Livestock counts and bins (Assets04a, Assets04a_1 ...) for SSD and CMR.
  # ZMB roster columns (Assets041 ...) are positions, not types, so they are not renamed.
  if (country != "ZMB") {
    k <- names(livestock_groups)
    old <- c(old, paste0("Assets04", k), outer(paste0("Assets04", k), paste0("_", 1:3), paste0))
    new <- c(new, paste0("lvs_", livestock_groups), outer(paste0("lvs_", livestock_groups), paste0("_", 1:3), paste0))
  }

  base <- sub("^(G1_|G2_|g2_)", "", names(df))   # SSD G1_ and CMR g2_ prefixes
  idx  <- match(base, old)
  new_names <- ifelse(is.na(idx), names(df), new[idx])

  if (anyDuplicated(new_names)) {
    stop(country, ": renaming would create duplicate columns: ",
         paste(unique(new_names[duplicated(new_names)]), collapse = ", "),
         ". Coalesce the prefixed and unprefixed versions first.")
  }
  left <- names(df)[is.na(idx) & grepl("^(G1_|G2_|g2_)?Assets0", names(df))]
  if (length(left) > 0) message(country, ": not renamed: ", paste(left, collapse = ", "))

  names(df) <- new_names
  df
}


