idf_component_register(
    SRCS "main.c"
    INCLUDE_DIRS "."
    REQUIRES esp_wifi esp_netif esp_event nvs_flash esp_timer driver lwip
)

# Read HOTSPOT_0_SSID / HOTSPOT_0_PASSWORD from root .env if present
set(ENV_FILE "${CMAKE_CURRENT_LIST_DIR}/../../../.env")
if(EXISTS "${ENV_FILE}")
    file(STRINGS "${ENV_FILE}" ENV_LINES)
    foreach(LINE ${ENV_LINES})
        if(LINE MATCHES "^HOTSPOT_0_SSID=\"([^\"]*)\"")
            target_compile_definitions(${COMPONENT_LIB} PRIVATE CSI_ENV_WIFI_SSID="${CMAKE_MATCH_1}")
        elseif(LINE MATCHES "^HOTSPOT_0_PASSWORD=\"([^\"]*)\"")
            target_compile_definitions(${COMPONENT_LIB} PRIVATE CSI_ENV_WIFI_PASSWORD="${CMAKE_MATCH_1}")
        endif()
    endforeach()
endif()
