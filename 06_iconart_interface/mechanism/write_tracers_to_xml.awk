#!/bin/awk -f
# Attribution: modified from write_tracers_to_xml.awk in the data package of
# Hoshyaripour et al. (2026), "The atmospheric composition component of the ICON modeling
# framework: ICON-ART version 2025.10", Geosci. Model Dev., 19, 1645-1681,
# https://doi.org/10.5194/gmd-19-1645-2026; KIT RADAR dataset
# https://doi.org/10.35097/yuabhmjfkj38kyen, licensed CC BY 4.0
# (https://creativecommons.org/licenses/by/4.0/). This modified version is under the same licence.

function ltrim(s) { sub(/^[ \t\r\n]+/, "", s); return s }
function rtrim(s) { sub(/[ \t\r\n]+$/, "", s); return s }
function trim(s)  { return rtrim(ltrim(s)); }

function remove(s){sub(/\(\//, "", s); return s}
function remove2(s){sub(/\/\)/, "", s); return s}
function remove_ireals(s){sub(/\_ireals/, "", s); return s}

function add_string(string1, string2)
{
  # Add string2 to string1, using a comma as separator. If necessary,
  # also add a line break.
  separator = ""
  if (length(string1) > 0) {
    separator = ", "
    if (length(gensub(".*\n", "", "g", string1))+length(string2) > 70) {
      separator = ", &\n  "
    }
  }
  return string1 separator string2
}

# Function to process each line and compute molecular weight
function process_line(line) {
  # Extract the compound name (before '=')
  match(line, /^([A-Za-z0-9]+)/, arr)
  compound_name = arr[1]

  for (i in arr_spec) {

    # Check if the compound name is in the hardcoded list
    if (trim(compound_name) == trim(arr_spec[i])) {
  
      # Match and extract the formula part between '=' and ';'
      match(line, /= *([^;]*) *;/, arr)
      formula = arr[1]
  
      # Clean up formula
      gsub(/[^A-Za-z0-9 ]/, "", formula)
      # Initialize molecular weight
      weight = 0
  
      # Split the formula into atomic components (elements and their counts)
      n_atom_type = split(formula, atoms, " ")
  
      # Process each atom/group in the formula
      for (j = 1; j <= n_atom_type; j++) {
        atom = atoms[j]
        # Check if the atom is preceded by a number (multiplier)
        if (atom ~ /^[0-9]+[A-Za-z]+$/) {
            # Extract the number and element
            match(atom, /^([0-9]+)([A-Za-z]+)$/, arr)
            multiplier = arr[1]
            element = arr[2]
        } else {
            multiplier = 1
            element = atom
        }
  
        weight += multiplier * atomic_weight[element]
      }
      arr_mol[i] = weight
      break
    }
  }
}


BEGIN {
    printf "started reading \n"
    xml_file = "mecca_tracers.xml"
    n = 1
    n2 = 1
    m = 1
    x1 = 1

    # S8: the hard-coded MOZART init/latbc list is replaced by the S8 parameter
    # file (ARGV[4], s8_icon/mech/s8_tracer_params.txt, written by
    # build_species_table.py): name|heff|f0|win|wsub|init_mode|latbc

    # atomic weights to compute MW for tracers
    atomic_weight["O"] = 15.9994
    atomic_weight["H"] = 1.00797
    atomic_weight["N"] = 14.0067
    atomic_weight["Cl"] = 35.453
    atomic_weight["C"] = 12.011
    atomic_weight["S"] = 32.06
    atomic_weight["F"] = 18.9984
    atomic_weight["Br"] = 79.904
    atomic_weight["I"] = 126.9045
    atomic_weight["Hg"] = 200.59

    chemfile        = ARGV[1]
    compfile        = ARGV[2]
    processfile     = ARGV[3]
    paramfile       = ARGV[4]

    printf "\<\?xml version=\"1.0\" encoding=\"UTF-8\"\?\>\n" >> xml_file
    printf "\<\!DOCTYPE tracers SYSTEM \"tracers_gp.dtd\"\>\n\n" >> xml_file
    printf "\<tracers\>\n" >> xml_file

  }

# ---------------------------------------------------------------------------------------
# -- create array 'arr_spec' containing MECCA names of chemical species
# -- create array 'arr_number' with corresponding index
# -- create array 'arr_mol' setting default molecular weight to 1 for each species   
# ---------------------------------------------------------------------------------------
  {
    if (FILENAME == chemfile){
    if (match($0, "INTEGER.*ind_([A-Za-z0-9_]+) = ", arr) != 0) {
        split($0, basesub, "::")
        split(basesub[2], basesub2, "=")
        if (basesub2[2] != 0) {
            split(basesub2[1], basesub3, "_")
            for (i in basesub3) { leni = i }
		  	if (i == 2) { 
                arr_spec[n] = basesub3[2]
            } else if (i == 3) {
                string = "_"
                arr_spec[n] = basesub3[2] string basesub3[3]
            }
            arr_spec[n] = trim(arr_spec[n])
            arr_number[n] = basesub2[2]
            arr_mol[n] = "1"
			n = n+1
	    }  
    }
    }
  }
  
# ---------------------------------------------------------------------------------------
# -- extract molecular weight for MECCA tracers
# ---------------------------------------------------------------------------------------

{ 
  if (FILENAME == compfile) {
      # Read the file line by line
      while ((getline < FILENAME) > 0) {
          # Skip lines that are empty or start with symbols other than chemical elements
          if ($0 ~ /^[#{}]/ || length($0) == 0) {
              continue
          }

          # Process the current line
          process_line($0)
      }
  }
}

# ---------------------------------------------------------------------------------------
# -- extract info abt advection of MECCA tracers 
# ---------------------------------------------------------------------------------------

{
    if (FILENAME == processfile){
      # split current line (field separator is "|" ) and save in array "items":
      split($0, items, "|")
      for (k = 1; k < n; k++) {
        match_str1 = trim(items[2])
        match_str2 = trim(arr_spec[k])
        if(match_str1 == match_str2) {
          # S8: CAABA 4.6.0 columns: 9 I_advect (KIT script read 8 = I_force_init),
          # 10 I_convect, 11 I_vdiff
          arr_adv[k]  = trim(items[9])
          arr_conv[k] = trim(items[10])
          arr_vdif[k] = trim(items[11])
        }
      }
    }
}

# ---------------------------------------------------------------------------------------
# -- S8: deposition, washout, init_mode and latbc per species (parameter file)
# ---------------------------------------------------------------------------------------

{
    if (FILENAME == paramfile){
      split($0, p, "|")
      prm_heff[trim(p[1])] = trim(p[2])
      prm_f0[trim(p[1])]   = trim(p[3])
      prm_win[trim(p[1])]  = trim(p[4])
      prm_wsub[trim(p[1])] = trim(p[5])
      prm_init[trim(p[1])] = trim(p[6])
      prm_latbc[trim(p[1])] = trim(p[7])
    }
}

# ---------------------------------------------------------
# -- Collect information and write to XML file ------------
# ---------------------------------------------------------


END {
  {
  
    for (k=1; k<n; k++){
      full[k] = "TRUE"

  # ------------------------------------------------------
  # -- set info abt convection and turbulence
  # ------------------------------------------------------

      if (!(trim(arr_spec[k]) in prm_init)) {
        printf "ERROR: no S8 parameter row for %s\n", arr_spec[k] > "/dev/stderr"
        exit 1
      }
      if (arr_adv[k] == "") {
        printf "ERROR: no process_gas.tbl row for %s\n", arr_spec[k] > "/dev/stderr"
        exit 1
      }
      if (arr_adv[k] == "OFF"){
  	    iconv[k] = 0
  	    iturb[k] = 0
      } else {
        arr_adv[k] = "hadv52aero"
        # S8: convection and vertical diffusion from I_convect / I_vdiff
  	    iconv[k] = (arr_conv[k] == "ON") ? 1 : 0
  	    iturb[k] = (arr_vdif[k] == "ON") ? 1 : 0
      }

  # ------------------------------------------------------
  # -- write XML file
  # ------------------------------------------------------ 

      out_str[1] = sprintf("  \<meccatracer id=\"%s\" full=\"TRUE\" chemtr=\"FALSE\"\>\n", arr_spec[k])
      out_str[2] = sprintf("    \<tag001 type=\"char\"\>full\<\/tag001\>\n")
      out_str[3] = sprintf("    \<mol_weight type=\"real\"\>%sE-3\<\/mol_weight\>\n", arr_mol[k])
      out_str[4] = sprintf("    \<transport type=\"char\"\>%s\<\/transport\>\n", arr_adv[k])
      out_str[5] = sprintf("    \<number type=\"int\"\>%s\<\/number\>\n", arr_number[k])
      out_str[6] = sprintf("    \<unit type=\"char\"\>mol mol-1\<\/unit\>\n")
      out_str[7] = sprintf("    \<iconv type=\"int\"\>%s\<\/iconv\>\n", iconv[k])
      out_str[8] = sprintf("    \<iturb type=\"int\"\>%s\<\/iturb\>\n", iturb[k])
      out_str[9] = sprintf("    \<c_solve type=\"char\"\>mecca\<\/c_solve\>\n")
      out_str[10] = sprintf("    \<init_name type=\"char\"\>%s\<\/init_name\>\n", arr_spec[k] string "full")
      out_str[13] = sprintf("  \<\/meccatracer\>\n")
      sp = trim(arr_spec[k])
      # S8: init_mode and latbc from the S8 parameter file (KIT: hard-coded MOZART list)
      extra = sprintf("    \<init_mode type=\"int\"\>%s\<\/init_mode\>\n", prm_init[sp])
      if (prm_latbc[sp] == "file")
        extra = extra sprintf("    \<latbc type=\"char\"\>file\<\/latbc\>\n")
      # S8: dry deposition (ART art_calc_v_drydep) and washout (art_calc_loss_wetdepo)
      if (prm_heff[sp] + 0 > 0 && iturb[k] == 1) {
        vdmol = sqrt(arr_mol[k] / 18.015)
        extra = extra sprintf("    \<idep type=\"int\"\>1\<\/idep\>\n")
        extra = extra sprintf("    \<heff type=\"real\"\>%s\<\/heff\>\n", prm_heff[sp])
        extra = extra sprintf("    \<reac type=\"real\"\>%s\<\/reac\>\n", prm_f0[sp])
        extra = extra sprintf("    \<vdmol1 type=\"real\"\>%.3f\<\/vdmol1\>\n", vdmol)
        extra = extra sprintf("    \<vdmol2 type=\"real\"\>%.3f\<\/vdmol2\>\n", vdmol)
      }
      if (prm_win[sp] + 0 > 0 && arr_adv[k] != "OFF") {
        extra = extra sprintf("    \<iwash type=\"int\"\>1\<\/iwash\>\n")
        extra = extra sprintf("    \<win type=\"real\"\>%s\<\/win\>\n", prm_win[sp])
        extra = extra sprintf("    \<wsub type=\"real\"\>%s\<\/wsub\>\n", prm_wsub[sp])
      }
      printf "%s%s%s%s%s%s%s%s%s%s%s%s", out_str[1], out_str[2], out_str[3], out_str[4], out_str[5], out_str[6], out_str[7], out_str[8], out_str[9], out_str[10], extra, out_str[13] >> xml_file
    }
    printf "\<\/tracers\>" >> xml_file
  }
}