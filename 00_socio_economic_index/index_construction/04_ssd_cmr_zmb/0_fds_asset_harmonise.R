# ==============================================================================
# 0_fds_asset_harmonise.R
# Shared asset and livestock harmonisation for FDS South Sudan 2023,
# Cameroon 2024 and Zambia 2025.
#
# Source this file from each country cleaning script, then call
#   harmonise_assets(<raw main data>, country = "ZMB" | "SSD" | "CMR")
# which returns one row per household with harmonised asset names.
#
# Note
#   * Binary assets: 1 = Yes -> 1, 2 = No -> 0, 98/99/blank -> NA.
#   * Only items asked in that country are returned, so that bind_rows()
#     leaves structural NA (item not in questionnaire) for the others.
#   * Livestock counts are harmonised to seven groups (a to g as in SSD/CMR),
#     then binned 1-4 / 5-9 / 10+ as in the original scripts.
#   
# ==============================================================================

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(stringr)
  library(tibble)
})

# ------------------------------------------------------------------------------
# 1. Crosswalk df
#   
# ------------------------------------------------------------------------------
asset_crosswalk <- tribble(
  ~harmonised,          ~label,                         ~ZMB,          ~SSD,           ~CMR,
  "asset_radio",        "Radio",                        "Assets01",    "Assets01",     "Assets01",
  "asset_tv",           "Television",                   "Assets01b",   "Assets01b",    "Assets01b",
  "asset_fixedphone",   "Landline/table phone",         NA,            "Assets01c",    "Assets01c",
  "asset_fridge",       "Refrigerator",                 "Assets01d",   "Assets01d",    "Assets01d",
  "asset_cddvd",        "CD/DVD player",                NA,            "Assets01e",    "Assets01e",
  "asset_fan",          "Fan",                          NA,            "Assets01f",    "Assets01f",
  "asset_aircon",       "Air conditioner",              "Assets01g",   "Assets01g",    "Assets01g",
  "asset_cooker",       "Cooker (modern)",              NA,            NA,             "Assets01h",
  "asset_stove_trad",   "Traditional stove/kanun",      NA,            "Assets01h",    NA,
  "asset_gasstove",     "Gas (or kerosene) stove",      NA,            "Assets01i",    "Assets01i",
  "asset_grainmill",    "Grain mill",                   "Assets01j",   NA,             "Assets01j",
  "asset_grindstone",   "Grinding stone",               NA,            "Assets01j",    NA,
  "asset_mixer",        "Mixer/blender",                NA,            "Assets01k",    "Assets01k",
  "asset_generator",    "Generator",                    "Assets01l",   "Assets01l",    "Assets01l",
  "asset_solar",        "Solar panel",                  "Assets01m",   "Assets01m",    "Assets01m",
  "asset_wallclock",    "Wall clock",                   NA,            "Assets01n",    "Assets01n",
  "asset_modem",        "Modem/router",                 "Assets01o",   "Assets01o",    "Assets01o",
  "asset_cable",        "Cable TV",                     "Assets01p",   "Assets01p",    "Assets01p",
  "asset_waterpump",    "Water pump",                   "Assets01q",   "Assets01q",    "Assets01q",
  "asset_chair",        "Chair",                        NA,            "Assets01r",    NA,
  "asset_mattress",     "Mattress",                     NA,            "Assets01s_a",  NA,
  "asset_bed",          "Bed",                          "Assets01s_b", "Assets01s_b",  NA,
  "asset_sofa",         "Sofa",                         "Assets01t",   "Assets01t",    NA,
  "asset_roomcooler",   "Room cooler",                  NA,            "Assets01u",    NA,
  "asset_washmachine",  "Washing machine",              "Assets01v",   "Assets01v",    NA,
  "asset_camera",       "Camera (not phone)",           "Assets01w",   "Assets01w",    NA,
  "asset_sewing",       "Sewing machine",               NA,            "Assets01x",    NA,
  "asset_hammermill",   "Hammer mill",                  "Assets01y",   NA,             NA,
  "asset_lighting",     "Lighting tools",               NA,            "Assets01y",    NA,
  "asset_geyser",       "Geyser (water heater)",        "Assets01z",   NA,             NA,
  "asset_freezer",      "Freezer",                      NA,            "Assets01z",    NA,
  "asset_satdish",      "Satellite dish",               NA,            "Assets01aa",   NA,
  "asset_plough",       "Plough",                       "Assets01aa",  "Assets01cc",   NA,
  "asset_microwave",    "Microwave",                    "Assets01ab",  NA,             NA,
  "asset_seeds",        "Seeds for planting",           NA,            "Assets01bb",   NA,
  "asset_irrigation",   "Diesel irrigation system",     NA,            "Assets01dd",   NA,
  "asset_hoe",          "Hoe",                          NA,            "Assets01ee",   NA,
  "asset_maloda",       "Maloda",                       NA,            "Assets01ff",   NA,
  "asset_spade",        "Spade",                        NA,            "Assets01gg",   NA,
  "asset_axe",          "Axe",                          NA,            "Assets01hh",   NA,
  "asset_panga",        "Panga",                        NA,            "Assets01ii",   NA,
  "asset_sprayer",      "Spraying cans",                NA,            "Assets01jj",   NA,
  "asset_harrow",       "Harrow",                       NA,            "Assets01kk",   NA,
  "asset_ridger",       "Ridger",                       NA,            "Assets01ll",   NA,
  "asset_cultivator",   "Cultivators",                  NA,            "Assets01mm",   NA,
  "asset_spreader",     "Spreaders",                    NA,            "Assets01nn",   NA,
  "asset_watch",        "Hand watch",                   "Assets02a",   "Assets02a",    "Assets02a",
  "asset_mobile",       "Mobile phone",                 "Assets02b",   "Assets02b",    "Assets02b",
  "asset_smartphone",   "Smartphone",                   "Assets02c",   "Assets02c",    "Assets02c",
  "asset_bicycle",      "Bicycle",                      "Assets02d",   "Assets02d",    "Assets02d",
  "asset_motorcycle",   "Motorcycle/scooter",           "Assets02e",   "Assets02e",    "Assets02e",
  "asset_car",          "Car",                          "Assets02f_a", "Assets02f_a",  "Assets02f_a",
  "asset_truck",        "Truck",                        "Assets02f_b", "Assets02f_b",  "Assets02f_b",
  "asset_boat_nomotor", "Boat without motor/canoe",     "Assets02g",   "Assets02g",    "Assets02g",
  "asset_boat_motor",   "Boat with motor",              "Assets02h",   NA,             "Assets02h",
  "asset_cart",         "Animal drawn cart",            "Assets02i",   NA,             "Assets02i",
  "asset_tractor",      "Tractor",                      "Assets02j",   "Assets02j",    NA,
  "asset_computer",     "Laptop/computer",              "Assets02l",   "Assets02l",    "Assets02l",
  "asset_tablet",       "Tablet",                       NA,            NA,             "Assets02m",
  "asset_shoes",        "Pair of shoes",                NA,            "Assets02n",    NA,
  "livestock_any",      "Owns any livestock",           "Assets03",    "Assets03",     "Assets03"
)

# Items asked in all three countries: use these for a pooled asset index
core_assets <- asset_crosswalk |>
  filter(!is.na(ZMB), !is.na(SSD), !is.na(CMR)) |>
  pull(harmonised)

livestock_groups <- c(a = "milkcows", b = "othercattle", c = "equine",
                      d = "goats", e = "sheep", f = "poultry", g = "pigs")

# Zambia roster type codes (Livestock_ms) -> harmonised group
# 1 trad cattle, 2 dairy, 3 beef, 4 other cattle, 5 oxen, 6 horses/donkeys/mules,
# 7 goats, 8 sheep, 9 chickens, 10 guinea fowl, 11 quail, 12 ducks/geese,
# 13 other poultry, 14 pigs, 15 rabbits, 16 beehives
zmb_livestock_map <- c(
  `1` = "othercattle", `2` = "milkcows", `3` = "othercattle", `4` = "othercattle",
  `5` = "othercattle", `6` = "equine",   `7` = "goats",       `8` = "sheep",
  `9` = "poultry",     `10` = "poultry", `11` = "poultry",    `12` = "poultry",
  `13` = "poultry",    `14` = "pigs",    `15` = "rabbits",    `16` = "beehives"
)

