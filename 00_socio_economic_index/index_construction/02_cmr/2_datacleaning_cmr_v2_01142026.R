
#rm(list = ls())

# List of packages to load
pkgs <- c(
  "haven", "tidyverse",  "readxl",  "tidyr", 'labelled',  "stringr" ,'scales'
)

# Install missing packages and load all packages
invisible(lapply(pkgs, function(pkg) {
  if (!require(pkg, character.only = TRUE, quietly = TRUE)) {
    install.packages(pkg, dependencies = TRUE)
    library(pkg, character.only = TRUE)
  }
}))

# ---------------------------------------------------------------------------
# 1. Read in the main_cmr dataset and basic recodes
# ---------------------------------------------------------------------------

main_cmr = readRDS("survey_data/FDS_CMR_2024_main.rds")
df_geopoints = stringr::str_split_fixed(main_cmr$Final_04,' ',n=4)  |> data.frame()  |> select(X1, X2)
main_cmr$lon = df_geopoints$X1
main_cmr$lat = df_geopoints$X2

#write.csv(main_cmr,'main_cameroon_orig.csv')

# Create a population group label.  The new instrument uses Intro_07 with
# three categories.  If the older Intro_07_1 is present it will be used
# instead.
main_cmr <- main_cmr %>% mutate(
  pop_groups = case_when(
      Intro_07 == 1 ~ "refugee",
      Intro_07 == 2 ~ "asylum-seeker",
      Intro_07 == 3 ~ "host community member",
      TRUE ~ as.character(Intro_07)
    )    
  )

# ---------------------------------------------------------------------------
# 3. Improved water source variables
# ---------------------------------------------------------------------------

main_cmr <- main_cmr %>%
  mutate(
    # Improved drinking water source classification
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
    # Combine time-to-source components.  The new survey asks whether the
    # roundtrip is less than one hour (BD20_2 = 1) or an hour or more
    # (BD20_2 = 2).  If BD20_2 == 1 the time is recorded in minutes in
    # BD20_3.  If BD20_2 == 2 the time is recorded as hours (BD20_4) and
    # additional minutes (BD20_5).  We convert everything to minutes.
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
    Improved_dw_final = case_when(
      Improved_dw == 1 & (Improved_dw_Loc == 1 | Improved_dw_access == 1) ~ 1,
      TRUE ~ 0
    )
  )



# ---------------------------------------------------------------------------
# 4. Improved sanitation and shared facility indicators
# ---------------------------------------------------------------------------

main_cmr <- main_cmr %>%
  mutate(
    Improved_san = case_when(
      SAN01 %in% c(11, 12, 13, 14, 18, 21, 22, 31) ~ 1,
      SAN01 %in% c(23, 41, 51, 95, 96) ~ 0,
      TRUE ~ NA_real_
    ),
    shared_san_facility = case_when(
      SAN05 == 1 ~ 1,
      SAN05 %in% c(2, 98) ~ 0,
      SAN01 %in% c(95, 96) ~ 0,
      TRUE ~ NA_real_
    )
  )

# prev_df = main_cmr |> select(shared_san_facility, Improved_san, Improved_dw, time_to_access_water_min, Improved_dw )
# View(prev_df)

# ---------------------------------------------------------------------------
# 5. Clean cooking fuel indicator
# ---------------------------------------------------------------------------

main_cmr <- main_cmr %>%
  mutate(
    Clean_cookingfuel = case_when(
      HC01 == 2 ~ 0,  # no food/drink consumed in household
      HC02 %in% c(1, 2, 3, 4, 5) ~ 1,  # solar cooker, electric stove, piped natural gas, biogas, LPG
      HC04 %in% c(0, 1, 11) ~ 1,       # domestic gas (GPL), alcohol/ethanol, processed biomass
      HC04 %in% c(2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 96) ~ 0,
      HC02 %in% c(6, 7, 8, 9, 10, 11, 96) ~ 0,
      TRUE ~ NA_real_
    )
  )

# ---------------------------------------------------------------------------
# 6. Electricity indicator
# ---------------------------------------------------------------------------

main_cmr <- main_cmr %>%
  mutate(
# HE05 is asked iff  HE01=1, 2, 7, 96
    electricity = case_when(
      (HE01 %in% c(1, 2, 7)) & !is.na(HE05_hours) & HE05_hours >= 1 & HE05_hours != 98 ~ 1,
      (HE01 %in% c(3, 4, 5, 6, 7)) & (HE02a %in% c("A", "B", "C", "D", "E", "F", "G")) ~ 1,
      TRUE ~ 0
    )
  ) 

# ---------------------------------------------------------------------------
# 7. Crowding indicator
# ---------------------------------------------------------------------------

# HH18: In addition to your household members, how many people are sharing this living space? 
# main_cmr <- main_cmr %>%
#   mutate(
#     memsleep = ifelse(
#       is.na(number_of_hhmembers) | is.na(HH14) | HH14 == 0,
#       number_of_hhmembers / 1,
#       number_of_hhmembers / HH14
#     ),
#     crowding_cat = ifelse(memsleep > 3, 1, 0)
#   )

# ---------------------------------------------------------------------------
# 8. Land ownership and legal documentation
# ---------------------------------------------------------------------------

# Select common variables for recoding.  These names correspond to the
common_variables <- c(
  "BD01",  # drinking_water_source
  "BD01a", # drinking_water_location
  "HE01",  # electicity_or_light_source_most_used
  "SAN01", # main_toilet_facility
  "HC01",  # cooking_at_hh_level
  "HC02",  # hh_cooking_source
  "HC04",  # hh_cooking_fuel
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
common_variables_df <- main_cmr %>% select(all_of(common_variables))
names(common_variables_df) <- rename_common_variables

# Recode land ownership categories to descriptive labels.
common_variables_df <- common_variables_df %>%
  mutate(
    land_ownership = case_when(
      land_ownership == 1 ~ "Yes",
      land_ownership == 2 ~ "No",
      # land_ownership == 3 ~ "Friend Or Relative",
      # land_ownership == 4 ~ "NGO/Non-Religious Charity",
      # land_ownership == 5 ~ "Government Agency Or Municipality",
      # land_ownership == 6 ~ "UNHCR",
      # land_ownership == 7 ~ "Religious Organization/ Charity",
      # land_ownership == 8 ~ "Foreign Government",
      # land_ownership == 9 ~ "Unowned/Squatting",
      # land_ownership == 96 ~ "Other (Specify)",
      land_ownership == 98 ~ "Don't know",
      land_ownership == 99 ~ "Prefer not to respond",
      TRUE ~ as.character(land_ownership)
    ),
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
    drinking_water_location = case_when(
      drinking_water_location == 1 ~ "In Own Dwelling",
      drinking_water_location == 2 ~ "In Own Yard/Plot",
      drinking_water_location == 3 ~ "Elsewhere",
      TRUE ~ as.character(drinking_water_location)
    ),
    cooking_at_hh_level = case_when(
      cooking_at_hh_level == 1 ~ "Yes",
      cooking_at_hh_level == 2 ~ "No",
      cooking_at_hh_level == 3 ~ "No appliances in the household",
      TRUE ~ as.character(cooking_at_hh_level)
    ),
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



# ---------------------------------------------------------------------------
# 9. Create housing indicator variables
# ---------------------------------------------------------------------------

#Housing
##In South Sudan, if HH01 housing type 3 (traditional house such as tukul) or 4 (tent), the respondents were not asked about material of walls (HH02), roof (HH03) and floor (HH06)
###all obs HH01 = 4 (tent) we assume walls = no walls, roof = no roof, floor = earth/sand
main_cmr <- main_cmr %>%
  mutate(
    HH02 = ifelse(HH01 == 3 & is.na(HH02), 50, ifelse(HH01 == 4 & is.na(HH02), 11, HH02)),
    HH03 = ifelse(HH01 == 3 & is.na(HH03), 12, ifelse(HH01 == 4 & is.na(HH03), 11, HH03)),
    HH06 = ifelse(HH01 == 3 & is.na(HH06), 11, ifelse(HH01 == 4 & is.na(HH06), 11, HH06))
  )


main_cmr <- main_cmr %>%
  mutate(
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

derived_vars = main_cmr |>  select(HH02_finished,
    HH03_finished,
    HH06_finished,
    HH02_rudimentary,
    HH03_rudimentary,
    HH06_rudimentary,
    HH02_natural,
    HH03_natural,
    HH06_natural)

# ---------------------------------------------------------------------------
# 9. Create livestock indicator variables
# ---------------------------------------------------------------------------

# Standardise missing and unknown codes to 0 for livestock counts.  Assets04a–Assets04g.  All
# variables beginning with Assets04 will be cleaned in the same way.  The
# resulting grouped indicators (x_1, x_2, x_3) reflect 1–4 animals, 5–9
# animals and ≥10 animals respectively.
main_cmr <- main_cmr %>%
  mutate(across(starts_with("Assets04"), ~ ifelse(is.na(.) | . == 99, 0, .))) %>%
  mutate(
    Assets04a_1 = ifelse(Assets04a >= 1 & Assets04a <= 4, 1, 0),
    Assets04a_2 = ifelse(Assets04a >= 5 & Assets04a <= 9, 1, 0),
    Assets04a_3 = ifelse(Assets04a >= 10 & Assets04a != 99, 1, 0),
    Assets04b_1 = ifelse(Assets04b >= 1 & Assets04b <= 4, 1, 0),
    Assets04b_2 = ifelse(Assets04b >= 5 & Assets04b <= 9, 1, 0),
    Assets04b_3 = ifelse(Assets04b >= 10 & Assets04b != 99, 1, 0),
    Assets04c_1 = ifelse(Assets04c >= 1 & Assets04c <= 4, 1, 0),
    Assets04c_2 = ifelse(Assets04c >= 5 & Assets04c <= 9, 1, 0),
    Assets04c_3 = ifelse(Assets04c >= 10 & Assets04c != 99, 1, 0),
    Assets04d_1 = ifelse(Assets04d >= 1 & Assets04d <= 4, 1, 0),
    Assets04d_2 = ifelse(Assets04d >= 5 & Assets04d <= 9, 1, 0),
    Assets04d_3 = ifelse(Assets04d >= 10 & Assets04d != 99, 1, 0),
    Assets04e_1 = ifelse(Assets04e >= 1 & Assets04e <= 4, 1, 0),
    Assets04e_2 = ifelse(Assets04e >= 5 & Assets04e <= 9, 1, 0),
    Assets04e_3 = ifelse(Assets04e >= 10 & Assets04e != 99, 1, 0),
    Assets04f_1 = ifelse(Assets04f >= 1 & Assets04f <= 4, 1, 0),
    Assets04f_2 = ifelse(Assets04f >= 5 & Assets04f <= 9, 1, 0),
    Assets04f_3 = ifelse(Assets04f >= 10 & Assets04f != 99, 1, 0),
    Assets04g_1 = ifelse(Assets04g >= 1 & Assets04g <= 4, 1, 0),
    Assets04g_2 = ifelse(Assets04g >= 5 & Assets04g <= 9, 1, 0),
    Assets04g_3 = ifelse(Assets04g >= 10 & Assets04g != 99, 1, 0)
  ) %>%
  # Remove raw livestock count variables to avoid duplication downstream
  select(-c(Assets04a, Assets04b, Assets04c, Assets04d, Assets04e,
            Assets04f))#, Assets03))

# ---------------------------------------------------------------------------
# 10. Recode other asset variables and access to bank accounts
# ---------------------------------------------------------------------------


main_cmr <- main_cmr %>%
  mutate(across(
    c(HH_30a, starts_with("Assets01"), starts_with("Assets02")),
    ~ {
      out <- ifelse(. == 1, 1,
             ifelse(. %in% c(98, 99), NA, 0))
      # Replace missing values with 0
      replace_na(out, 0)
    }
  ))

# ---------------------------------------------------------------------------
# 11. Calculate agricultural land area (if plot variables are present)
# ---------------------------------------------------------------------------

# A helper function to convert land area units.  In the new instrument
# Land21a may be missing; if so Land21 is assumed to already be in
# hectares.


calculate_land <- function(land_type, land_size, unit_measurement = NA) {
  if (is.na(land_type) || !grepl("B", land_type)) {
    return(0)
  }
  # If the unit indicator is missing assume Land21 is in hectares
  if (is.na(unit_measurement)) {
    return(as.numeric(land_size))
  }
  unit_measurement <- as.numeric(unit_measurement)
  if (is.na(unit_measurement)) {
    return(as.numeric(land_size))
  }
  if (unit_measurement == 2) {
    # acres
    return(as.numeric(land_size))
  } else if (unit_measurement == 4) {
    # Local units to (acres)
    return(as.numeric(land_size) * 0.42)
  } else if (unit_measurement == 3) {
    # square metres
    return(as.numeric(land_size) / 10000)
  }
  return(0)
}


# Apply the helper across plots  If the plot-level
plot_vars <- c("Land09_1", "Land19a_1", "Land19b_1",
               "Land09_2", "Land19a_2", "Land19b_2",
               "Land09_3", "Land19a_3", "Land19b_3",
               "Land09_4", "Land19a_4", "Land19b_4")


if (all(plot_vars %in% names(main_cmr))) {
  main_cmr <- main_cmr %>%
    rowwise() %>%
    mutate(
      agricultural_land_ha = sum(
        calculate_land(Land09_1, Land19a_1, Land19b_1),
        calculate_land(Land09_2, Land19a_2, Land19b_2),
        calculate_land(Land09_3, Land19a_3, Land19b_3),
        calculate_land(Land09_4, Land19a_4, Land19b_4),
        na.rm = TRUE
      )
    ) %>%
     ungroup()# %>%
    # select(-starts_with("Plot"))
}

stem_vars = main_cmr |> select(Land01,HH_30a, agricultural_land_ha,
    starts_with("Assets01"),
    starts_with("Assets02"),
    starts_with("Assets04"))

# ---------------------------------------------------------------------------
# 12. Assemble the final subset and save
# ---------------------------------------------------------------------------

# Combine key variables for further analysis.  If ``main_cmr_fds_key_vars`` is

final_04 = data.frame(stringr::str_split_fixed(main_cmr$Final_04,pattern = ' ',n=3))
names(final_04) = c('lon','lat','altitude')
final_04 <- final_04 |>  select(lat, lon) |>
  mutate(lat = as.numeric(lat),
         lon = as.numeric(lon))
main_cmr = cbind(main_cmr,final_04)

main_cmr_fds_key_vars <- main_cmr %>%
  select(all_of(
    intersect(c("start", "end", "Intro_01a", "pop_groups",
                "lon", "lat"), names(main_cmr))
  ))



main_cmr_fds_key_vars <- main_cmr %>%
  select(all_of(
    intersect(c("start", "end", "Intro_01a", "pop_groups", "lon", "lat"
                 ), names(main_cmr))
  ))



# main_cmr_fds_subset <- main_cmr %>%
#   select(Improved_dw, Improved_dw_final, electricity, shared_san_facility,
#          Improved_san, crowding_cat, Clean_cookingfuel,
#          time_to_access_water_min, number_of_hhmembers)

# main_cmr_fds_subset <- main_cmr %>%
#   select(Improved_dw, Improved_dw_final, electricity, shared_san_facility,
#          Improved_san, Clean_cookingfuel,
#          time_to_access_water_min, number_of_hhmembers)

main_cmr_fds_subset <- main_cmr %>%
  select(Improved_dw, Improved_dw_final, electricity, shared_san_facility,
         Improved_san, Clean_cookingfuel,
         time_to_access_water_min)

main_cmr_fds_subset_data <- bind_cols(main_cmr_fds_key_vars, common_variables_df, main_cmr_fds_subset,derived_vars,stem_vars)

cat("No. of selected variables: ", ncol(main_cmr_fds_subset_data), "\n")

main_cmr_fds_subset_data <- main_cmr_fds_subset_data |> 
  mutate(Improved_dw = ifelse(is.na(Improved_dw),0,Improved_dw),
        Improved_dw_final = ifelse(is.na(Improved_dw_final),0,Improved_dw_final),
        Improved_san = ifelse(is.na(Improved_san),0,Improved_san),
        shared_san_facility = ifelse(is.na(shared_san_facility),0,shared_san_facility),
        hh_cooking_fuel = ifelse(is.na(hh_cooking_fuel),0,hh_cooking_fuel),
        hh_cooking_source = ifelse(is.na(hh_cooking_source),0,hh_cooking_source),
        Clean_cookingfuel = ifelse(is.na(Clean_cookingfuel),0,Clean_cookingfuel),
        cooking_at_hh_level = ifelse(is.na(cooking_at_hh_level),0,cooking_at_hh_level),
       # crowding_cat = ifelse(is.na(crowding_cat),0,crowding_cat),
        drinking_water_source = ifelse(is.na(drinking_water_source),0,drinking_water_source),
        main_toilet_facility = ifelse(is.na(main_toilet_facility),0,main_toilet_facility)               
)|> 
  filter(!is.na(lon)) |> 
  filter(!is.na(lat))

sum(main_cmr_fds_subset_data == 99, na.rm = TRUE)
sum(main_cmr_fds_subset_data == 98, na.rm = TRUE)
#sum(!is.na(df1)) # 0.3% of the all cells.
# Replace the identified position values with 0
main_cmr_fds_subset_data[main_cmr_fds_subset_data == 99] <- 0
main_cmr_fds_subset_data[main_cmr_fds_subset_data == 98] <- 0

main_cmr_fds_subset_data[] <- lapply(main_cmr_fds_subset_data, function(x) {
  x[is.na(x)] <- if (is.character(x)) "Missing" else 0
  x
})


# # Custom color palette
# custom_colors <- c("Refugee returnees" = "#5394b0ff", "IDPs" = "#2cb4eeff")

# # Missing values by population group
# missing_by_group <- main_cmr_fds_subset_data %>%
#   group_by(pop_groups) %>%
#   summarise(across(everything(), ~sum(is.na(.)))) %>%
#   pivot_longer(-pop_groups, names_to = "variable", values_to = "n_missing") %>%
#   group_by(pop_groups) %>%
#   mutate(
#     group_n = ifelse(pop_groups == "Refugee returnees", 
#                      sum(main_cmr_fds_subset_data$pop_groups == "Refugee returnees"),
#                      sum(main_cmr_fds_subset_data$pop_groups == "IDPs")),
#     pct_missing = round(n_missing / group_n * 100, 2)
#   ) %>%
#   select(-group_n)

# # Visualization of missing patterns
# missing_group_plot <- missing_by_group %>%
#   filter(pct_missing > 0) %>%
#   ggplot(aes(x = reorder(variable, pct_missing), y = pct_missing, fill = pop_groups)) +
#   geom_bar(stat = "identity", position = "dodge", alpha = 0.8) +
#   coord_flip() +
#   scale_fill_manual(values = custom_colors) +
#   scale_y_continuous(labels = percent_format(scale = 1)) +
#   labs(
#     title = "Missing Values Comparison Between Population Groups",
#     x = NULL,
#     y = "Percentage Missing",
#     fill = "Population Group"
#   ) +
#   theme(legend.position = "bottom")

# print(missing_group_plot)



# Save the cleaned and recoded dataset.  Update the file path as needed.
# write.csv(main_cmr_fds_subset_data, "survey_data/main_cmr_01142026.csv", row.names = FALSE)

