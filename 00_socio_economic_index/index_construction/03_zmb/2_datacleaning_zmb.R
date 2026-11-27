# ==============================================================================
# DATA CLEANING & ASSET INDEX PREPARATION: UNHCR ZAMBIA FDS 2025
# Aligned with Cameroon (CMR) & South Sundan (SSD) Logic - 
# ==============================================================================

# rm(list = ls())


# 1. LOAD PACKAGES
# ------------------------------------------------------------------------------
# Install missing packages and load all packages
pkgs <- c("haven", "tidyverse", "readxl", "tidyr", "labelled", "stringr")
invisible(lapply(pkgs, function(pkg) {
  if (!require(pkg, character.only = TRUE, quietly = TRUE)) {
    install.packages(pkg, dependencies = TRUE)
    library(pkg, character.only = TRUE)
  }
}))

# 2. READ DATA & GEOPROCESSING
# ------------------------------------------------------------------------------
# Loading the Zambia CSV 
main_zmb <- read.csv("survey_data/UNHCR_ZAM_2025_FDS_v2_data_main.csv")

# Extract Lat/Lon if stored in the same string format as CMR
# If Zambia data already has lon/lat columns, this step is for safety/alignment
# if("Final_04" %in% names(main_zmb)) {
#   df_geopoints <- stringr::str_split_fixed(main_zmb$Final_04, ' ', n=4) %>% 
#     data.frame() %>% 
#     select(X1, X2)
#   main_zmb$lon <- as.numeric(df_geopoints$X1)
#   main_zmb$lat <- as.numeric(df_geopoints$X2)
# }

main_zmb <- main_zmb |> 
  mutate(lat = main_zmb$Final_04_latitude,
         lon = main_zmb$Final_04_longitude)



# 3. POPULATION GROUPS & STRATA
# ------------------------------------------------------------------------------
# CHANGE FROM CMR: Zambia has 4 categories for Intro_07 instead of 3.
#   CMR: 1=Refugee, 2=Asylum-seeker, 3=Host community member
#   ZAM: 1=Refugee, 2=Asylum-seeker, 3=Host community member, 4=Former refugees [NEW]
# For Zambia Intro_07 is already coded so  we just need to rename the variable name
main_zmb <- main_zmb %>% 
  mutate(
    pop_groups = as.character(Intro_07)
    )
  

# 4. WATER, SANITATION & HYGIENE (WASH)
# ------------------------------------------------------------------------------
main_zmb <- main_zmb %>%
  mutate(
    # Improved drinking water source classification (JMP standard)
    # [11.] PIPEDINTODWELLING[12.]PIPEDTOYARD/PLOT[13.]PIPEDTONEIGHBOUR[14.]PUBLICTAP/STANDPIPE[21.]TUBEWELL/
    # BOREHOLE/HANDPUMP [31.]PROTECTEDWELL[32.]UNPROTECTEDWELL[41.]PROTECTEDSPRING[42.]UNPROTECTEDSPRING[51.]
    # RAINWATER[61.]TANKER-TRUCKFROMPROTECTEDSOURCE[62.]TANKER-TRUCKFROMUNPROTECTEDSOURCE[71.]CARTWITHSMALL
    # TANK[72.]WATERKIOSK[81.]SURFACEWATER(RIVER,DAM,LAKE,POND,STREAM,CANAL,IRRIGATIONCHANNEL)[91.]BOTTLEDWATER
    # [92.] SACHETWATER[93.]DONTCOLLECTWATERFROMANOTHERSOURCE/NOOTHERSOURCEOFWATER[96.]OTHER(specify)
    Improved_dw = case_when(
      BD01 %in% c(11, 12, 13, 14, 21, 31, 41, 51, 61, 71, 72, 91, 92) ~ 1,
      BD01 %in% c(32, 42, 62, 81, 96) ~ 0,
      TRUE ~ NA_real_
    ),
    # Improved water source located in dwelling/yard or reachable within 30 minutes
    Improved_dw_Loc = case_when(
      BD01 %in% c(11, 12) ~ 1,
      BD01 %in% c(13, 14, 21, 31, 41, 51) & BD01a %in% c(1, 2) ~ 1,
      BD01 %in% c(13, 14, 21, 31, 41, 51) & BD01a == 3 ~ 0,
      TRUE ~ NA_real_
    ),
        
    # Unified time_to_access reconstruction
    # How long does it take for members of your household to go to the main source of drinking water, stay in a queue, get water, and come back? Please do not include time spent socialising.
    # BD20_2: 1 = <1hr, 2 = >=1hr
    time_to_access_water_min = case_when(
      !is.na(BD20_2) & BD20_2 == 1 ~ as.numeric(BD20_3),
      !is.na(BD20_2) & BD20_2 == 2 ~ as.numeric(BD20_4) * 60 + as.numeric(BD20_5),
      TRUE ~ NA_real_
    ),
    Improved_dw_access = case_when(
      BD01 %in% c(11, 12, 91, 92) ~ 1,
      BD01 %in% c(13, 14, 21, 31, 41, 51, 61, 71, 72) &
        ( (time_to_access_water_min < 30) | (BD22 == 1) ) ~ 1,
      TRUE ~ 0
    ),
    # Final Access Indicator (Improved source + <30 mins round trip)
    Improved_dw_final = case_when(
      Improved_dw == 1 & (Improved_dw_Loc == 1 | Improved_dw_access == 1) ~ 1,
      TRUE ~ 0
    ),    
    # Improved Sanitation
    # SAN01. What kind of toilet facility do members of your household use most of the time?
    # [11.] FLUSH/POURFLUSHTOPIPEDSEWERSYSTEM[12.]FLUSH/POURFLUSHTOSEPTICTANK[13.]FLUSH/POURFLUSHTOPITLATRINE
    # [14.] FLUSH/POURFLUSHTOOPENDRAIN[18.]FLUSH/POURFLUSHTODKWHERE[21.]VENTILATEDIMPROVEDPITLATRINE[22.]
    # PIT LATRINEWITHSLAB[23.]PITLATRINEWITHOUTSLAB/OPENPIT[31.]COMPOSTINGTOILET[41.]BUCKET[51.]HANGINGTOILET/
    # HANGING LATRINE[95.]NOFACILITY/BUSH/FIELD[96.]OTHER(SPECIFY)
    Improved_san = case_when(
      SAN01 %in% c(11, 12, 13, 14, 18, 21, 22, 31) ~ 1,
      SAN01 %in% c(23, 41, 51, 95, 96) ~ 0,
      TRUE ~ NA_real_
    ),
    
    # Shared Sanitation Facility
    # SAN05: Do you share this toilet facility with others who are not members of your household?
    # 1. Yes; 2. No; 98. Don't know; 99. Refuse to answer
    shared_san_facility = case_when(
      SAN05 == 1 ~ 1,
      SAN05 %in% c(2, 98) ~ 0,
      TRUE ~ NA_real_
    )
  )



# prev_df = main_zmb |> select(shared_san_facility, Improved_san, Improved_dw, time_to_access_water_min, Improved_dw )
# View(prev_df)

# 5. ELECTRICITY & CLEAN ENERGY
# ------------------------------------------------------------------------------

main_zmb <- main_zmb %>%
    mutate(
    # HE05 is asked iff  HE01=1, 2, 7, 96
    electricity = case_when(
      (HE01 %in% c(1, 2, 7)) & !is.na(HE05_hours) & HE05_hours >= 1 & HE05_hours != 98 ~ 1,
      (HE01 %in% c(3, 4, 5, 6, 7)) & (HE02a %in% c("A", "B", "C", "D", "E", "F", "G")) ~ 1,
      TRUE ~ 0
    ),
  
    Clean_cookingfuel = case_when(
      HC01 == 2 ~ 0,  # no food/drink consumed in household
      HC02 %in% c(1, 2, 3, 4, 5) ~ 1,  # solar cooker, electric stove, piped natural gas, biogas, LPG
      HC04 %in% c(0, 1, 11) ~ 1,       # domestic gas (GPL), alcohol/ethanol, processed biomass
      HC04 %in% c(2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 96) ~ 0,
      HC02 %in% c(6, 7, 8, 9, 10, 11, 96) ~ 0,
      TRUE ~ NA_real_
    )
  )

# prev_df = main_zmb |> select(electricity, Clean_cookingfuel)
# View(prev_df)

# 6. HOUSING MATERIALS 
# In survey data (DHS or FDS), housing materials are primary indicators of household wealth.
# Surveys often have "skip logic" errors: for example, if a house is a "traditional hut," 
# the interviewer might forget to ask what the walls are made of because it's "obvious." 
# This code fixes those missing values (imputation) and then classifies the materials.
# ------------------------------------------------------------------------------
# Aligned with CMR logic: Imputing materials based on dwelling type HH01
# 3 = Trad. House (mud/thatch), 4 = Tent (natural/none)

main_zmb <- main_zmb %>%
  #  1: Impute missing housing materials based on Dwelling Type (HH01)
  mutate(
    # If Traditional House (3) set Walls to Mud (50); If Tent (4) set to Plastic/None (11)
    # 50 - Mud Bricks/Traditional; 11 - "No walls" or "Plastic sheeting"
    HH02 = ifelse(HH01 == 3 & is.na(HH02), 50, ifelse(HH01 == 4 & is.na(HH02), 11, HH02)),
    
    # If Traditional House (3) set Roof to Thatch (12); If Tent (4) set to Tarpaulin (11)
    # 12 - Thatch/Palm leaves; 11 - Plastic/Tarpaulin
    HH03 = ifelse(HH01 == 3 & is.na(HH03), 12, ifelse(HH01 == 4 & is.na(HH03), 11, HH03)),
    
    # For both Traditional Houses and Tents, assume the Floor is Earth/Sand (11)
    HH06 = ifelse(HH01 == 3 & is.na(HH06), 11, ifelse(HH01 == 4 & is.na(HH06), 11, HH06)),
   
  #  2: Create Wealth Index indicators
  # Standardize codes 31-36 as "Finished" (High-quality) materials
 
    HH02_finished = ifelse(HH02 %in% c(31:36), 1, 0), # High-quality Walls
    HH03_finished = ifelse(HH03 %in% c(31:36), 1, 0), # High-quality Roof
    HH06_finished = ifelse(HH06 %in% c(31:36), 1, 0),  # High-quality Floor
  # Wall, roof, floor classification (HH02, HH03, HH06 codes SAME between CMR and ZAM)
    HH02_WI = case_when(
    HH02 %in% c(11, 12, 13) ~ "natural",
    HH02 %in% c(21, 22, 23, 24, 25, 26, 50) ~ "rudimentary",
    HH02 %in% c(31, 32, 33, 34, 35, 36) ~ "finished",
    TRUE ~ NA_character_
  ),
  HH03_WI = case_when(
    HH03 %in% c(11, 12, 13) ~ "natural",
    HH03 %in% c(21, 22, 23, 24) ~ "rudimentary",
    HH03 %in% c(31, 32, 33, 34, 35, 36) ~ "finished",
    TRUE ~ NA_character_
  ),
  HH06_WI = case_when(
    HH06 %in% c(11, 12) ~ "natural",
    HH06 %in% c(21, 22) ~ "rudimentary",
    HH06 %in% c(31, 32, 33, 34, 35, 36) ~ "finished",
    TRUE ~ NA_character_
  ),
  HH02_finished = case_when(HH02_WI == "finished" ~ 1, TRUE ~ 0),
  HH03_finished = case_when(HH03_WI == "finished" ~ 1, TRUE ~ 0),
  HH06_finished = case_when(HH06_WI == "finished" ~ 1, TRUE ~ 0),
  HH02_rudimentary = case_when(HH02_WI == "rudimentary" ~ 1, TRUE ~ 0),
  HH03_rudimentary = case_when(HH03_WI == "rudimentary" ~ 1, TRUE ~ 0),
  HH06_rudimentary = case_when(HH06_WI == "rudimentary" ~ 1, TRUE ~ 0),
  HH02_natural = case_when(HH02_WI == "natural" ~ 1, TRUE ~ 0),
  HH03_natural = case_when(HH03_WI == "natural" ~ 1, TRUE ~ 0),
  HH06_natural = case_when(HH06_WI == "natural" ~ 1, TRUE ~ 0)
)



# prev_df = main_zmb |> select(HH02, HH03, HH06,HH02_finished,HH03_finished,HH06_finished )
# View(prev_df)

# 7. ASSET BINNING & LIVESTOCK
# ------------------------------------------------------------------------------
# Cleaning Assets04 livestock 
# Livestock owned by the household during the last 12 months
# [1.] TRADITIONALCATTLE[10.]GUINEAFOWL[11.]QUAIL[12.]DUCKSORGEESE[13.]OTHERPOULTRY[14.]PIGS[15.]RABBITS[16.]
# BEEHIVES [2.]DAIRYCATTLE[3.]BEEFCATTLE[4.]OTHERCATTLE[5.]OXEN[6.]HORSES,DONKEYS,ORMULES[7.]GOATS[8.]SHEEP[9.]CHICKENS
# SHIFT: Zambia uses HHmembersize instead of number_of_hhmembers

main_zmb <- main_zmb %>%
  mutate(across(starts_with("Assets04"), ~ ifelse(is.na(.) | . == 99, 0, .))) 
  # mutate(
  #   cow_bin   = case_when(Assets04a >= 10 ~ 3, Assets04a >= 5 ~ 2, Assets04a >= 1 ~ 1, TRUE ~ 0),
  #   goat_bin  = case_when(Assets04b >= 10 ~ 3, Assets04b >= 5 ~ 2, Assets04b >= 1 ~ 1, TRUE ~ 0)
           # )

livestock_vars_zam <- paste0("Assets04", 1:7)

# Check which livestock variables exist in the dataset
livestock_vars_present <- livestock_vars_zam[livestock_vars_zam %in% names(main_zmb)]

if (length(livestock_vars_present) > 0) {
  # Standardise missing and unknown codes to 0
  main_zmb <- main_zmb %>%
    mutate(across(all_of(livestock_vars_present), ~ ifelse(is.na(.), 0, .)))

  # Create binned indicators for each livestock type
  # CHANGED variable names: CMR used Assets04a_1, Assets04a_2, Assets04a_3
  #                          ZAM uses Assets041_1, Assets041_2, Assets041_3
  for (v in livestock_vars_present) {
    main_zmb <- main_zmb %>%
      mutate(
        !!paste0(v, "_1") := ifelse(.data[[v]] >= 1  & .data[[v]] <= 4, 1, 0),
        !!paste0(v, "_2") := ifelse(.data[[v]] >= 5  & .data[[v]] <= 9, 1, 0),
        !!paste0(v, "_3") := ifelse(.data[[v]] >= 10 & .data[[v]] != 99, 1, 0)
      )
  }

  # Remove raw livestock count variables
  main_zmb <- main_zmb %>% select(-all_of(livestock_vars_present))
}

# Binary asset transformation (Assets01: Household, Assets02: Personal)
main_zmb <- main_zmb %>% #select(-c("Assets01Trigger","Assets01_time" )) |> 
  mutate(across(starts_with("Assets01"), ~ ifelse(is.na(.) | . == 99| . == 98, 0, .))) |> 
  mutate(across(c(starts_with("Assets01"), starts_with("Assets02")), 
                ~ ifelse(. == 1, 1, 0)))

# 8. LAND AREA CALCULATION
# ------------------------------------------------------------------------------
# ref: https://www.giz.de/de/downloads/giz2023-en-zambia-farmer-business-school.pdf
# Meter squared (m2)
# Hectare (ha): 1 ha is 10,000 m2
# 1 Acre: 4,000 m² (e.g. 50m x 80m, or 40m x100m)
# 1 Hectare: 2.5 acres
# 1 Lima: 2,500 m2 (e.g. 50m x50m, or 25m x 100m)
# 1 Hectare : 4 Lima

# To standardize all measurements to Hectare,

calculate_land_hectares <- function(land_type, land_size, unit_measurement = NA) {
  # 1. Validation: Return 0 if data is missing or land isn't "Owned/Used" (Code B)
  if (is.na(land_type) || !grepl("B", land_type)) {
    return(0)
  }
  
  land_size <- as.numeric(land_size)
  if (is.na(land_size)) return(0)
  
  # 2. If unit is missing, we assume the user already provided Hectares
  if (is.na(unit_measurement)) {
    return(land_size)
  }
  
  unit_measurement <- as.numeric(unit_measurement)
  
  # 3. Standardizing all units to HECTARES
  if (unit_measurement == 1) {
    # Label 1: Already in Hectares
    return(land_size)
    
  } else if (unit_measurement == 2) {
    # Label 2: Square Meters to Hectares (1 ha = 10,000 m2)
    return(land_size / 10000)
    
  } else if (unit_measurement == 3) {
    # Label 3: Acres to Hectares (1 ha = 2.5 acres, so 1 acre = 1/2.5)
    return(land_size / 2.5)
    
  } else if (unit_measurement == 4) {
    # Label 4: Lima to Hectares (1 ha = 4 Lima, so 1 Lima = 0.25)
    return(land_size * 0.25)
    
  } else {
    # 96. Other: Return 0 
    return(0)
  }
}


# CHANGED: ZAM has PlotN_VarName format with up to 6 plots (
plot_vars_zam <- c(
  "Plot1_Land09", "Plot1_Land19a", "Plot1_Land19b",
  "Plot2_Land09", "Plot2_Land19a", "Plot2_Land19b",
  "Plot3_Land09", "Plot3_Land19a", "Plot3_Land19b",
  "Plot4_Land09", "Plot4_Land19a", "Plot4_Land19b",
  "Plot5_Land09", "Plot5_Land19a", "Plot5_Land19b",
  "Plot6_Land09", "Plot6_Land19a", "Plot6_Land19b"
)

if (all(plot_vars_zam %in% names(main_zmb))) {
  main_zmb <- main_zmb %>%
    rowwise() %>%
    mutate(
      agricultural_land_ha = sum(
        # CHANGED: Variable names from Land09_1 → Plot1_Land09, etc.
        calculate_land_hectares(Plot1_Land09, Plot1_Land19a, Plot1_Land19b),
        calculate_land_hectares(Plot2_Land09, Plot2_Land19a, Plot2_Land19b),
        calculate_land_hectares(Plot3_Land09, Plot3_Land19a, Plot3_Land19b),
        calculate_land_hectares(Plot4_Land09, Plot4_Land19a, Plot4_Land19b),
        calculate_land_hectares(Plot5_Land09, Plot5_Land19a, Plot5_Land19b),
        calculate_land_hectares(Plot6_Land09, Plot6_Land19a, Plot6_Land19b),
        na.rm = TRUE
      )
    ) %>%
    ungroup()
} else {
  # If not all plot variables are present, try with available ones
  cat("WARNING: Not all plot variables found. Available plot vars:\n")
  cat(paste(plot_vars_zam[plot_vars_zam %in% names(main_zmb)], collapse = ", "), "\n")
  main_zmb$agricultural_land_ha <- NA_real_
}


# ---------------------------------------------------------------------------
# 9. Crowding indicator 
# ---------------------------------------------------------------------------
# HH18: In addition to your household members, how many people sharing this space?
# HH15 (rooms for sleeping) and HHmembersize are available in ZAM.
main_zmb <- main_zmb %>%
  mutate(
    memsleep = ifelse(
      is.na(HHmembersize) | is.na(HH15) | HH15 == 0,
      HHmembersize / 1,
      HHmembersize / HH15
    ),
    crowding_cat = ifelse(memsleep > 3, 1, 0)
  )



# ---------------------------------------------------------------------------
# 8. Common variables selection and recoding - alignment
# ---------------------------------------------------------------------------
# Variable names are the SAME across SSD, CMR, and ZAM for these core indicators.

common_variables <- c(
  "BD01",   # drinking_water_source
  "BD01a",  # drinking_water_location
  "HE01",   # electicity_or_light_source_most_used
  "SAN01",  # main_toilet_facility
  "HC01",   # cooking_at_hh_level
  "HC02",   # hh_cooking_source
  "HC04",   # hh_cooking_fuel
  "Land01", # land_ownership
  "Land02"  # landownership_legal_docs
)
rename_common_variables <- c(
  "drinking_water_source",
  "drinking_water_location",
  "electicity_or_light_source_most_used",
  "main_toilet_facility",
  "cooking_at_hh_level",
  "hh_cooking_source",
  "hh_cooking_fuel",
  "land_ownership",
  "landownership_legal_docs"
)

# Create a subset of the common variables and rename them.
common_variables_df <- main_zmb %>% select(all_of(common_variables))
names(common_variables_df) <- rename_common_variables

# Recode land ownership categories (same codes as CMR: 1=Yes, 2=No, 98=DK, 99=Refuse)
common_variables_df <- common_variables_df %>%
  mutate(
    land_ownership = case_when(
      land_ownership == 1 ~ "Yes",
      land_ownership == 2 ~ "No",
      land_ownership == 98 ~ "Don't know",
      land_ownership == 99 ~ "Prefer not to respond",
      TRUE ~ as.character(land_ownership)
    ),
    # BD01 value labels are the SAME between CMR and ZAM
    drinking_water_source = case_when(
      drinking_water_source == 11 ~ "Piped Into Dwelling",
      drinking_water_source == 12 ~ "Piped Into Yard/Plot",
      drinking_water_source == 13 ~ "Piped To Neighbor",
      drinking_water_source == 14 ~ "Public Tap/Standpipe",
      drinking_water_source == 21 ~ "Tube Well/Borehole",
      drinking_water_source == 31 ~ "Protected Dug Well",
      drinking_water_source == 32 ~ "Protected Spring",
      drinking_water_source == 41 ~ "Protected spring",
      drinking_water_source == 42 ~ "Unprotected Spring",
      drinking_water_source == 51 ~ "Rain Water Collection",
      drinking_water_source == 61 ~ "Tanker Truck/Water Vendor",
      drinking_water_source == 62 ~ "Tanker-truck from unprotected source",
      drinking_water_source == 71 ~ "Cart With Small Tank/Drum",
      drinking_water_source == 72 ~ "Water Kiosk",
      drinking_water_source == 81 ~ "Surface Water (River, Stream, Pond, Dam, Canal)",
      drinking_water_source == 91 ~ "Bottled Water",
      drinking_water_source == 92 ~ "Sachet Water",
      drinking_water_source == 96 ~ "Other (Specify)",
      drinking_water_source == 98 ~ NA_character_,
      TRUE ~ as.character(drinking_water_source)
    ),
    # BD01a codes identical (1=In own dwelling, 2=In own yard/plot, 3=Elsewhere)
    drinking_water_location = case_when(
      drinking_water_location == 1 ~ "In Own Dwelling",
      drinking_water_location == 2 ~ "In Own Yard/Plot",
      drinking_water_location == 3 ~ "Elsewhere",
      TRUE ~ as.character(drinking_water_location)
    ),
    # HC01 codes identical (1=Yes, 2=No, plus 3=No appliances in CMR)
    # NOTE: ZAM does not have code 3
    cooking_at_hh_level = case_when(
      cooking_at_hh_level == 1 ~ "Yes",
      cooking_at_hh_level == 2 ~ "No",
      TRUE ~ as.character(cooking_at_hh_level)
    ),
    # Land02 codes identical (1=Yes, 2=No, 98=DK, 99=Refuse)
    landownership_legal_docs = case_when(
      landownership_legal_docs == 1 ~ "Yes",
      landownership_legal_docs == 2 ~ "No",
      landownership_legal_docs == 98 ~ "Don't know",
      landownership_legal_docs == 99 ~ "refuse to answer",
      TRUE ~ as.character(landownership_legal_docs)
    ),
    
    electicity_or_light_source_most_used = case_when(
      electicity_or_light_source_most_used == 0 ~ "No electricity in household",
      electicity_or_light_source_most_used == 1 ~ "National grid connection",
      electicity_or_light_source_most_used == 2 ~ "Local mini grid",
      electicity_or_light_source_most_used == 3 ~ "Solar home system",
      electicity_or_light_source_most_used == 4 ~ "Solar lantern",
      electicity_or_light_source_most_used == 5 ~ "Electric generator",
      electicity_or_light_source_most_used == 6 ~ "Rechargeable battery",
      electicity_or_light_source_most_used == 7 ~ "Dry cell battery/torch",
      electicity_or_light_source_most_used == 96 ~ "Other, specify",
      electicity_or_light_source_most_used == 98 ~ "Don't know",
      TRUE ~ as.character(electicity_or_light_source_most_used)
    ),
    # SAN01 value labels SAME between CMR and ZAM
    main_toilet_facility = case_when(
      main_toilet_facility == 11 ~ "Flush/pour flush to the piped sewer system",
      main_toilet_facility == 12 ~ "Flush/pour-flush to septic tank",
      main_toilet_facility == 13 ~ "Flush/pour-flush to pit latrine",
      main_toilet_facility == 14 ~ "Flush/pour-flush to open drain",
      main_toilet_facility == 18 ~ "Flush/pour-flush to don't know where",
      main_toilet_facility == 21 ~ "Ventilated improved pit latrine",
      main_toilet_facility == 22 ~ "Pit latrine with slab",
      main_toilet_facility == 23 ~ "Pit latrine without slab/open pit",
      main_toilet_facility == 31 ~ "Composting toilet",
      main_toilet_facility == 41 ~ "Bucket",
      main_toilet_facility == 51 ~ "Hanging toilet/hanging latrine",
      main_toilet_facility == 95 ~ "No facility/bush/field",
      main_toilet_facility == 96 ~ "Other (Specify)",
      TRUE ~ as.character(main_toilet_facility)
    ),
    # HC02 value labels SAME between CMR and ZAM
    hh_cooking_source = case_when(
      hh_cooking_source == 1 ~ "Solar cooker (thermal energy from the sun, not solar panels)",
      hh_cooking_source == 2 ~ "Electric stove",
      hh_cooking_source == 3 ~ "Piped natural gas stove",
      hh_cooking_source == 4 ~ "Biogas stove",
      hh_cooking_source == 5 ~ "Liquefied petroleum gas (LPG)/ cooking gas stove",
      hh_cooking_source == 6 ~ "Manufactured solid fuel stove",
      hh_cooking_source == 7 ~ "Traditional solid fuel stove (non-manufactured)",
      hh_cooking_source == 8 ~ "Liquid fuel stove",
      hh_cooking_source == 9 ~ "Moveable firepan",
      hh_cooking_source == 10 ~ "Three stone stove/open fire",
      hh_cooking_source == 11 ~ "Build stove with bricks and/or mud",
      hh_cooking_source == 96 ~ "Other, specify",
      TRUE ~ as.character(hh_cooking_source)
    ),
    hh_cooking_fuel = case_when(
      hh_cooking_fuel == 1  ~ "Liquefied Petroleum Gas (LPG)",                     
      hh_cooking_fuel == 2  ~ "Alcohol/ethanol",                                   
      hh_cooking_fuel == 3  ~ "Gasoline/diesel (not in generator)",                
      hh_cooking_fuel == 4  ~ "Kerosene/paraffin",                                 
      hh_cooking_fuel == 5  ~ "Coal/lignite unprocessed",                          
      hh_cooking_fuel == 6  ~ "Coal/lignite briquettes/pellets",                  
      hh_cooking_fuel == 7  ~ "Charcoal unprocessed",                              
      hh_cooking_fuel == 8  ~ "Charcoal briquettes/pellets",                       
      hh_cooking_fuel == 9  ~ "Wood",                                              
      hh_cooking_fuel == 10 ~ "Agricultural or crop residue/grass/straw/shrubs",   
      hh_cooking_fuel == 11 ~ "Animal waste/dung",                                 
      hh_cooking_fuel == 12 ~ "Processed biomass pellets/briquettes",              
      hh_cooking_fuel == 13 ~ "Woodchips",                                         
      hh_cooking_fuel == 14 ~ "Garbage/plastic",                                   
      hh_cooking_fuel == 15 ~ "Sawdust",                                           
      hh_cooking_fuel == 96 ~ "Other, specify",
      TRUE ~ as.character(hh_cooking_fuel)
    )
  )



# 10. FINAL ASSEMBLY & EXPORT
# ------------------------------------------------------------------------------

main_zmb_fds_key_vars <- main_zmb %>%
  select("ID","start", "end","Intro_01a_StartTime", "pop_groups",
 "agricultural_land_ha",'Land01',"HH_30a", "lon", "lat")
  

# Select stem asset - variables 
stem_vars <- main_zmb |> 
  select(-c("Assets01Trigger","Assets01_time" )) |> 
  select(
  #Land01, HH_30a, agricultural_land_ha,
  starts_with("Assets01"),
  starts_with("Assets02"),
  starts_with("Assets04")
)

# Cleaned indicators subset
main_zmb_fds_subset <- main_zmb %>%
  select(Improved_dw, Improved_dw_final, electricity, shared_san_facility,
         Improved_san, Clean_cookingfuel,
         time_to_access_water_min)

derived_vars <- main_zmb |> select(
  HH02_finished, HH03_finished, HH06_finished,
  HH02_rudimentary, HH03_rudimentary, HH06_rudimentary,
  HH02_natural, HH03_natural, HH06_natural
)

# Combine all subsets
main_zmb_fds_subset_v2 <- bind_cols(
  main_zmb_fds_key_vars,
  common_variables_df,
  main_zmb_fds_subset,
  derived_vars,
  stem_vars
)

# Replace NAs with 0 for key indicators (same as CMR)
main_zmb_fds_subset_v2 <- main_zmb_fds_subset_v2 |>
  mutate(
    Improved_dw = ifelse(is.na(Improved_dw), 0, Improved_dw),
    Improved_dw_final = ifelse(is.na(Improved_dw_final), 0, Improved_dw_final),
    Improved_san = ifelse(is.na(Improved_san), 0, Improved_san),
    shared_san_facility = ifelse(is.na(shared_san_facility), 0, shared_san_facility),
    hh_cooking_fuel = ifelse(is.na(hh_cooking_fuel), 0, hh_cooking_fuel),
    hh_cooking_source = ifelse(is.na(hh_cooking_source), 0, hh_cooking_source),
    Clean_cookingfuel = ifelse(is.na(Clean_cookingfuel), 0, Clean_cookingfuel),
    cooking_at_hh_level = ifelse(is.na(cooking_at_hh_level), 0, cooking_at_hh_level),
    # crowding_cat = ifelse(is.na(crowding_cat), 0, crowding_cat),
    drinking_water_source = ifelse(is.na(drinking_water_source), 0, drinking_water_source),
    main_toilet_facility = ifelse(is.na(main_toilet_facility), 0, main_toilet_facility)
  ) |>
  filter(!is.na(lon)) |>
  filter(!is.na(lat))


# This counts all cells equal to 99 in the whole data frame.
# 98 ~ "Don't know",
# 99 ~ "Prefer not to respond",
sum(main_zmb_fds_subset_v2 == 99, na.rm = TRUE)
sum(main_zmb_fds_subset_v2 == 98, na.rm = TRUE)
sum(!is.na(main_zmb_fds_subset_v2)) # 0.3% of the all cells.
# Replace the identified position values with 0
main_zmb_fds_subset_v2[main_zmb_fds_subset_v2 == 99] <- 0
main_zmb_fds_subset_v2[main_zmb_fds_subset_v2 == 98] <- 0

main_zmb_fds_subset_v2[] <- lapply(main_zmb_fds_subset_v2, function(x) {
  x[is.na(x)] <- if (is.character(x)) "Missing" else 0
  x
})

# Save aligned Zambia dataset
#write.csv(main_zmb_fds_subset_v2, "survey_data/main_zmb_wealth_aligned_2025.csv", row.names = FALSE)
