# Figure 7. M2 estimates from the selected GTWR refit, ordered as in Fig. 6.
# Run from the repository root. Optional arguments: results directory, climate mapping (.csv or .xlsx).
required_packages <- c("tidyverse", "readxl", "ggh4x", "scales", "cowplot")
absent <- required_packages[!vapply(required_packages, requireNamespace, quietly=TRUE, FUN.VALUE=logical(1))]
if(length(absent)) stop("Install the missing R packages first: ", paste(absent, collapse=", "))
suppressPackageStartupMessages({
  library(tidyverse)
  library(readxl)
  library(ggh4x)
  library(scales)
  library(cowplot)
})

# ---------- 2. Paths ----------
args <- commandArgs(trailingOnly=TRUE)
OUT <- if (length(args)) args[1] else "outputs/interval"
GTWR_CSV <- file.path(OUT, "Step6_Selected_GTWR_Local_Coefficients.csv")
mapping_path <- if (length(args) > 1L) args[2] else "configs/interval_climate_zones.csv"
if (!file.exists(mapping_path)) stop("Missing climate mapping: ", mapping_path)
FIG6_EXCEL <- if (grepl("[.]xlsx$", mapping_path, ignore.case=TRUE)) mapping_path else ""
FIG6_SHEET <- "Fig.6e23"
OPTIONAL_ZONE_CSV <- mapping_path
OUT_BASE <- file.path(OUT, "Fig7_M2_GTWR_BandwidthSelected_5Periods_Fig6Style")

if (!file.exists(GTWR_CSV)) stop("Missing Step6 re-estimated GTWR file: ", GTWR_CSV)
message("Fig.7 coefficient source [Step6 selected bandwidth]: ", GTWR_CSV)
bw_report <- file.path(OUT, "Step6_Bandwidth_Selection.csv")
if (file.exists(bw_report)) {
  bw_tbl <- read.csv(bw_report, stringsAsFactors=FALSE, fileEncoding="UTF-8-BOM")
  if ("SelectedForRefit" %in% names(bw_tbl)) {
    bw_selected <- bw_tbl[tolower(as.character(bw_tbl$SelectedForRefit)) == "true", , drop=FALSE]
    if (nrow(bw_selected) == 1L) {
      message(sprintf("Fig7 source: Step6 selected-bandwidth GTWR; %.0f km spatial / %.0f years temporal",
                      bw_selected$SpatialBandwidth_km, bw_selected$TemporalBandwidth_years))
    }
  }
}
if (!dir.exists(OUT)) dir.create(OUT, recursive = TRUE)

# ---------- 3. Orders and colors ----------
outcome_order <- c("CWE", "SDR", "RHI", "HQ", "CS", "NDR")
period_order <- c("2000-2005", "2005-2010", "2010-2015", "2015-2020", "2020-2023")
predictor_order <- c("dSSN", "dGM", "dIPLG", "dRW", "GCR", "LCR")
predictor_labels <- c("dSSN"="ΔSSN", "dGM"="ΔGM", "dIPLG"="ΔIPLG",
                      "dRW"="ΔRW", "GCR"="GCR", "LCR"="LCR")

# Original Fig.6 diverging palette (values are NOT min–max rescaled).
heatmap_colors <- c(
  "#2166ac", "#4393c3", "#92c5de", "#d1e5f0", "#f7f7f7",
  "#fddbc7", "#f4a582", "#d6604d", "#b2182b"
)

# Set TRUE for colored facet strips.
COLORED_STRIPS <- FALSE
outcome_colors <- c(
  "CWE"="#5A77D1", "SDR"="#44007A", "RHI"="#9AC2CD",
  "HQ"="#6B9B3C", "CS"="#82B7F5", "NDR"="#FAD77B"
)
zone_colors <- c(
  "WTSR"="#EC7A05", "MSHR"="#82B7F590", "SHR"="#82B7F590",
  "PTSR"="#16419480", "MTHR"="#FAD77B", "MSAR"="#E8EAF6",
  "HNSR"="#5A77D190", "DMR"="#9AC2CD99"
)

# ---------- 4. Province name standardization ----------
zh_province <- c(
  "北京"="Beijing", "天津"="Tianjin", "河北"="Hebei", "山西"="Shanxi",
  "山东"="Shandong", "河南"="Henan", "陕西"="Shaanxi", "辽宁"="Liaoning",
  "吉林"="Jilin", "黑龙江"="Heilongjiang", "西藏"="Tibet",
  "青海"="Qinghai", "广东"="Guangdong", "海南"="Hainan",
  "甘肃"="Gansu", "新疆"="Xinjiang", "上海"="Shanghai",
  "江苏"="Jiangsu", "浙江"="Zhejiang", "安徽"="Anhui",
  "福建"="Fujian", "江西"="Jiangxi", "湖北"="Hubei",
  "湖南"="Hunan", "广西"="Guangxi", "重庆"="Chongqing",
  "四川"="Sichuan", "贵州"="Guizhou", "云南"="Yunnan",
  "内蒙古"="Inner Mongolia", "宁夏"="Ningxia"
)
en_province <- c(
  "anhui"="Anhui", "beijing"="Beijing", "chongqing"="Chongqing",
  "fujian"="Fujian", "gansu"="Gansu", "guangdong"="Guangdong",
  "guangxi"="Guangxi", "guizhou"="Guizhou", "hainan"="Hainan",
  "hebei"="Hebei", "heilongjiang"="Heilongjiang", "henan"="Henan",
  "hubei"="Hubei", "hunan"="Hunan", "innermongolia"="Inner Mongolia",
  "neimenggu"="Inner Mongolia", "jiangsu"="Jiangsu", "jiangxi"="Jiangxi",
  "jilin"="Jilin", "liaoning"="Liaoning", "ningxia"="Ningxia",
  "qinghai"="Qinghai", "shaanxi"="Shaanxi", "shandong"="Shandong",
  "shanghai"="Shanghai", "shanxi"="Shanxi", "sichuan"="Sichuan",
  "tianjin"="Tianjin", "tianjing"="Tianjin", "tibet"="Tibet",
  "xizang"="Tibet", "xinjiang"="Xinjiang", "yunnan"="Yunnan",
  "zhejiang"="Zhejiang"
)
canonical_province <- function(x) {
  vapply(as.character(x), function(s) {
    if (is.na(s) || trimws(s) == "") return(NA_character_)
    s <- trimws(s)
    for (z in names(zh_province)) {
      if (grepl(z, s, fixed=TRUE)) return(unname(zh_province[[z]]))
    }
    key <- tolower(gsub("[^[:alnum:]]", "", s))
    key <- gsub("(province|autonomousregion|municipality)$", "", key)
    if (key %in% names(en_province)) return(unname(en_province[[key]]))
    s
  }, character(1), USE.NAMES=FALSE)
}
canonical_zone <- function(x) {
  toupper(gsub("[[:space:]]", "", trimws(as.character(x))))
}

# ---------- 5. Read actual M2 data and validate ----------
betas <- c("Beta_dSSN", "Beta_dGM", "Beta_dIPLG",
           "Beta_dRW", "Beta_GCR", "Beta_LCR")
need <- c("Province", "Period", "Outcome", "Model", "QC", betas)
raw <- readr::read_csv(GTWR_CSV, show_col_types=FALSE, progress=FALSE)
missing <- setdiff(need, names(raw))
if (length(missing)) stop("Step6 CSV missing fields: ", paste(missing, collapse=", "))

m2 <- raw %>%
  filter(Model == "M2_integrated") %>%
  mutate(Province=canonical_province(Province),
         Period=as.character(Period), Outcome=as.character(Outcome))

if (nrow(m2) != 930L || n_distinct(m2$Province) != 31L ||
    anyDuplicated(m2[c("Province", "Period", "Outcome")]) > 0L ||
    !setequal(unique(m2$Period), period_order) ||
    !setequal(unique(m2$Outcome), outcome_order)) {
  stop("M2 must contain unique 31 provinces × 5 periods × 6 outcomes = 930 rows.")
}

# ---------- 6. Climate-zone and province order ----------
if (file.exists(FIG6_EXCEL)) {
  message("Reading Fig.6 province/zone mapping from: ", FIG6_EXCEL)
  excel_map <- readxl::read_excel(FIG6_EXCEL, sheet=FIG6_SHEET)
  if (!all(c("Gene", "group2") %in% names(excel_map))) {
    stop("Original Fig6 worksheet must have columns 'Gene' and 'group2'.")
  }
  map_raw <- excel_map %>%
    select(Gene, group2) %>%
    tidyr::fill(group2, .direction="down") %>%
    transmute(Province=canonical_province(Gene), ClimateZone=canonical_zone(group2))
} else if (file.exists(OPTIONAL_ZONE_CSV)) {
  message("Reading province/zone mapping from: ", OPTIONAL_ZONE_CSV)
  other <- readr::read_csv(OPTIONAL_ZONE_CSV, show_col_types=FALSE)
  if (!all(c("Province", "ClimateZone") %in% names(other))) {
    stop("Fig7_Province_ClimateZone.csv needs Province and ClimateZone columns.")
  }
  map_raw <- other %>%
    transmute(Province=canonical_province(Province), ClimateZone=canonical_zone(ClimateZone))
} else {
  stop("Specify a CSV mapping or the original Excel mapping.")
}

map_raw <- map_raw %>%
  filter(!is.na(Province), Province != "", !is.na(ClimateZone), ClimateZone != "") %>%
  distinct(Province, ClimateZone)
if (anyDuplicated(map_raw$Province)) {
  stop("Some provinces are assigned to multiple climatic regions in the reference map.")
}

still_missing <- setdiff(unique(m2$Province), map_raw$Province)
if (length(still_missing)) stop("Climate group missing: ", paste(still_missing, collapse=", "))

climate_map <- map_raw %>%
  filter(Province %in% unique(m2$Province)) %>%
  mutate(ClimateZone = canonical_zone(ClimateZone))
zone_order <- unique(climate_map$ClimateZone)
province_order <- climate_map$Province
# Enforce contiguous zones while retaining the supplied within-zone ordering.
climate_map <- climate_map %>%
  mutate(SourceOrder=seq_len(n()), ClimateZone=factor(ClimateZone,levels=zone_order)) %>%
  arrange(ClimateZone, SourceOrder) %>%
  select(Province, ClimateZone)
zone_order <- as.character(unique(climate_map$ClimateZone))
province_order <- climate_map$Province
if (length(province_order) != 31L) stop("Province mapping should contain 31 unique records.")

# ---------- 7. Each province = five HORIZONTAL period stripes ----------
# ProvinceIndex 1 is at the TOP. Period 1 (2000–2005) is the TOP stripe.
province_tbl <- climate_map %>%
  mutate(ProvinceIndex=row_number(),
         YCenter=(31L-ProvinceIndex)*5L+3L,
         YBoundary=(31L-ProvinceIndex)*5L+0.5)

plot_df <- m2 %>%
  left_join(province_tbl, by="Province") %>%
  tidyr::pivot_longer(cols=all_of(betas), names_to="Predictor", values_to="Coefficient") %>%
  mutate(Predictor=sub("^Beta_", "", Predictor),
         PeriodIndex=match(Period, period_order),
         Y=(31L-ProvinceIndex)*5L+(6L-PeriodIndex),
         Outcome=factor(Outcome,levels=outcome_order),
         ClimateZone=factor(ClimateZone,levels=zone_order),
         Predictor=factor(Predictor,levels=predictor_order),
         Coefficient=if_else(QC=="PASS", as.numeric(Coefficient), NA_real_))

if (nrow(plot_df) != 5580L || anyNA(plot_df$Y)) {
  stop("Expected 5,580 panel cells with valid period/position coordinates.")
}
if (all(is.na(plot_df$Coefficient))) stop("No QC-passing local coefficients to plot.")

# Fixed symmetric scale, comparable across ALL six outcomes and predictors.
# Extend the scale only if coefficients exceed the unit range.
abs_max <- max(abs(plot_df$Coefficient), na.rm=TRUE)
color_lim <- max(1, ceiling(abs_max*10)/10)
message(sprintf("M2: %d local rows, %d heatmap cells; %d passing QC; color limits ±%.2f",
                nrow(m2), nrow(plot_df), sum(!is.na(plot_df$Coefficient)), color_lim))

# ---------- 8. Facet strips ----------
if (COLORED_STRIPS) {
  header_fills <- unname(outcome_colors[outcome_order])
  side_fills <- unname(zone_colors[zone_order])
  side_fills[is.na(side_fills)] <- "#F0F0F0"
  header_text_color <- "white"
} else {
  header_fills <- rep("#F1F1F1", length(outcome_order))
  side_fills <- rep("#F1F1F1", length(zone_order))
  header_text_color <- "#222222"
}
strips <- ggh4x::strip_themed(
  background_x=ggh4x::elem_list_rect(fill=header_fills, colour="grey80"),
  background_y=ggh4x::elem_list_rect(fill=side_fills, colour="grey80")
)

# ---------- 9. Main plot: same 6-column × region-row Fig6 structure ----------
main_plot <- ggplot(plot_df, aes(x=Predictor, y=Y, fill=Coefficient)) +
  geom_tile(width=0.99, height=0.99, colour="white", linewidth=0.11) +
  # Delineate the five annualized-change stripes belonging to each province.
  geom_hline(data=province_tbl, aes(yintercept=YBoundary),
             inherit.aes=FALSE, colour="grey55", linewidth=0.19) +
  ggh4x::facet_grid2(
    ClimateZone ~ Outcome, scales="free_y", space="free_y",
    `switch`="y", strip=strips
  ) +
  scale_x_discrete(
    breaks=predictor_order,
    labels=unname(predictor_labels[predictor_order]),
    expand=c(0,0)
  ) +
  scale_y_continuous(
    breaks=province_tbl$YCenter,
    labels=province_tbl$Province,
    expand=expansion(add=c(0.5,0.5))
  ) +
  scale_fill_gradientn(
    colours=heatmap_colors, limits=c(-color_lim,color_lim),
    oob=scales::squish, na.value="#D9D9D9", guide="none"
  ) +
  labs(x=NULL,y=NULL) +
  coord_cartesian(clip="off") +
  theme_test(base_family="serif",base_size=10) +
  theme(
    axis.text.x=element_text(color="black",angle=45,vjust=1,hjust=1,size=9.5),
    axis.text.y=element_text(color="#555555",size=10.5),
    axis.ticks=element_blank(),
    panel.spacing.x=grid::unit(1.3,"mm"),
    panel.spacing.y=grid::unit(0.8,"mm"),
    panel.grid=element_blank(),
    panel.border=element_rect(color="grey75",linewidth=0.3),
    strip.placement="outside",
    strip.text.x=element_text(color=header_text_color,face="bold",size=14),
    strip.text.y=element_text(color="#222222",face="bold",size=11),
    strip.background=element_rect(color="grey80"),
    plot.margin=margin(6,0,6,0)
  )

# ---------- 10. Custom RIGHT legend: colorbar + five-period guide ----------
# Keep the original Fig6's right-hand legend layout, but use scientifically
# correct labels: coefficient (not "Z-score") and 5 intervals (not 6 years).
n_grad <- 240L
grad <- tibble(
  Value=seq(-color_lim,color_lim,length.out=n_grad),
  Y=seq(0.50,1.02,length.out=n_grad)
)
tick_values <- seq(-color_lim,color_lim,length.out=5L)
tick_y <- 0.50+(tick_values+color_lim)/(2*color_lim)*0.52
period_y <- c(0.350,0.289,0.228,0.167,0.106)
period_key <- tibble(
  Label=gsub("-", "–", period_order, fixed=TRUE),
  Y=period_y
)
right_guide <- ggplot() +
  geom_tile(data=grad,aes(x=0.30,y=Y,fill=Value),
            width=0.27,height=0.52/(n_grad-1)+0.001) +
  geom_segment(data=tibble(Y=tick_y),
               aes(x=0.42,xend=0.47,y=Y,yend=Y),
               inherit.aes=FALSE,color="white",linewidth=0.5) +
  geom_text(data=tibble(Y=tick_y,Label=sprintf("%.1f",tick_values)),
            aes(x=0.53,y=Y,label=Label),hjust=0,size=3.5,family="serif") +
  annotate("text",x=0.06,y=1.122,label="Standardized\ncoefficient",
           hjust=0,vjust=1,fontface="bold",family="serif",size=4.2) +
  annotate("text",x=0.06,y=0.433,label="Interval\n(oldest first)",
           hjust=0,vjust=1,fontface="bold",family="serif",size=4.2) +
  geom_rect(data=period_key,aes(xmin=0.07,xmax=0.91,
                                ymin=Y-0.027,ymax=Y+0.027),
            inherit.aes=FALSE,fill="#F3F3F3",color="#888888",linewidth=0.25) +
  geom_text(data=period_key,aes(x=0.49,y=Y,label=Label),
            family="serif",fontface="bold",size=3.2) +
  scale_fill_gradientn(
    colours=heatmap_colors,limits=c(-color_lim,color_lim),
    oob=scales::squish,guide="none"
  ) +
  scale_x_continuous(limits=c(0,1.06),expand=c(0,0)) +
  scale_y_continuous(limits=c(0.055,1.16),expand=c(0,0)) +
  coord_cartesian(clip="off") +
  theme_void() +
  theme(plot.margin=margin(3,3,3,3))

# cowplot combines two plot panels while preserving the original-style
# six response columns and placing both legends in a dedicated right strip.
fig7 <- cowplot::plot_grid(
  main_plot,right_guide,nrow=1,rel_widths=c(0.90,0.10)
)

# ---------- 11. Save publication figures and plotting data ----------
# Fig7 is dense: 31 provinces × 5 stripes × 6 outcomes × 6 predictors.
fig_width_cm <- 54
fig_height_cm <- 37

write.csv(plot_df %>%
            select(Province,ClimateZone,Period,Outcome,Predictor,
                   Coefficient,QC,Y),
          paste0(OUT_BASE,"_PlotData.csv"),row.names=FALSE,fileEncoding="UTF-8")

# The vector PDF is convenient for final manuscript layout.
ggsave(paste0(OUT_BASE,".pdf"),plot=fig7,device=if (capabilities("cairo")) grDevices::cairo_pdf else grDevices::pdf,
       width=fig_width_cm,height=fig_height_cm,units="cm",
       limitsize=FALSE,bg="white")
ggsave(paste0(OUT_BASE,".tiff"),plot=fig7,device="tiff",
       width=fig_width_cm,height=fig_height_cm,units="cm",dpi=300,
       compression="lzw",limitsize=FALSE,bg="white")
ggsave(paste0(OUT_BASE,".png"),plot=fig7,device="png",
       width=fig_width_cm,height=fig_height_cm,units="cm",dpi=180,
       limitsize=FALSE,bg="white")

if (interactive()) print(fig7)
message("Fig.7 completed: ", OUT_BASE)
message("Five period stripes per province (oldest at top), six predictor columns per outcome.")
message("Source: Step6 selected-bandwidth GTWR M2. Original Fig.6 is not changed.")
