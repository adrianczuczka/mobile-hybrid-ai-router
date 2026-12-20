package com.hybridai.router.app.ui.theme

import android.os.Build
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp
import com.hybridai.router.app.ui.RoutingBadgeKind

private val LightColors = lightColorScheme(
    primary = Color(0xFF1A56DB),
    onPrimary = Color(0xFFFFFFFF),
    primaryContainer = Color(0xFFDBE7FF),
    onPrimaryContainer = Color(0xFF061E4A),
    secondary = Color(0xFF0D7668),
    onSecondary = Color(0xFFFFFFFF),
    secondaryContainer = Color(0xFFC5F4EB),
    onSecondaryContainer = Color(0xFF00201C),
    tertiary = Color(0xFF6B4FA8),
    onTertiary = Color(0xFFFFFFFF),
    tertiaryContainer = Color(0xFFECE2FF),
    onTertiaryContainer = Color(0xFF230C5B),
    error = Color(0xFFBA1A1A),
    onError = Color(0xFFFFFFFF),
    errorContainer = Color(0xFFFFDAD6),
    onErrorContainer = Color(0xFF410002),
    background = Color(0xFFF7F9FC),
    onBackground = Color(0xFF151921),
    surface = Color(0xFFF7F9FC),
    onSurface = Color(0xFF151921),
    surfaceVariant = Color(0xFFE4E9F2),
    onSurfaceVariant = Color(0xFF444B57),
    surfaceContainerLowest = Color(0xFFFFFFFF),
    surfaceContainerLow = Color(0xFFF1F5FA),
    surfaceContainer = Color(0xFFEBEEF5),
    surfaceContainerHigh = Color(0xFFE5E9F2),
    surfaceContainerHighest = Color(0xFFDEE3EE),
    outline = Color(0xFF747B88),
    outlineVariant = Color(0xFFC6CDD9),
)

private val DarkColors = darkColorScheme(
    primary = Color(0xFFAEC6FF),
    onPrimary = Color(0xFF002D6F),
    primaryContainer = Color(0xFF123F92),
    onPrimaryContainer = Color(0xFFDBE7FF),
    secondary = Color(0xFF5CE0CE),
    onSecondary = Color(0xFF003730),
    secondaryContainer = Color(0xFF005147),
    onSecondaryContainer = Color(0xFFC5F4EB),
    tertiary = Color(0xFFD3BEFF),
    onTertiary = Color(0xFF391E72),
    tertiaryContainer = Color(0xFF513789),
    onTertiaryContainer = Color(0xFFECE2FF),
    error = Color(0xFFFFB4AB),
    onError = Color(0xFF690005),
    errorContainer = Color(0xFF93000A),
    onErrorContainer = Color(0xFFFFDAD6),
    background = Color(0xFF0F1319),
    onBackground = Color(0xFFE3E7EF),
    surface = Color(0xFF0F1319),
    onSurface = Color(0xFFE3E7EF),
    surfaceVariant = Color(0xFF262D38),
    onSurfaceVariant = Color(0xFFBCC4D2),
    surfaceContainerLowest = Color(0xFF0A0D12),
    surfaceContainerLow = Color(0xFF161B23),
    surfaceContainer = Color(0xFF1B212B),
    surfaceContainerHigh = Color(0xFF232A36),
    surfaceContainerHighest = Color(0xFF2D3544),
    outline = Color(0xFF8891A0),
    outlineVariant = Color(0xFF3A4250),
)

private val HybridTypography = Typography(
    headlineSmall = TextStyle(
        fontWeight = FontWeight.SemiBold,
        fontSize = 22.sp,
        lineHeight = 28.sp,
        letterSpacing = (-0.2).sp,
    ),
    titleMedium = TextStyle(
        fontWeight = FontWeight.SemiBold,
        fontSize = 17.sp,
        lineHeight = 23.sp,
    ),
    titleSmall = TextStyle(
        fontWeight = FontWeight.SemiBold,
        fontSize = 14.sp,
        lineHeight = 20.sp,
    ),
    bodyLarge = TextStyle(
        fontWeight = FontWeight.Normal,
        fontSize = 15.5.sp,
        lineHeight = 23.sp,
    ),
    bodyMedium = TextStyle(
        fontWeight = FontWeight.Normal,
        fontSize = 14.5.sp,
        lineHeight = 21.sp,
    ),
    bodySmall = TextStyle(
        fontWeight = FontWeight.Normal,
        fontSize = 12.5.sp,
        lineHeight = 18.sp,
    ),
    labelLarge = TextStyle(
        fontWeight = FontWeight.SemiBold,
        fontSize = 13.5.sp,
        lineHeight = 18.sp,
    ),
    labelMedium = TextStyle(
        fontWeight = FontWeight.Medium,
        fontSize = 12.sp,
        lineHeight = 16.sp,
    ),
    labelSmall = TextStyle(
        fontWeight = FontWeight.Medium,
        fontSize = 11.sp,
        lineHeight = 15.sp,
    ),
)

data class BadgeColors(
    val container: Color,
    val content: Color,
)

@Composable
fun badgeColorsFor(kind: RoutingBadgeKind): BadgeColors {
    val dark = isSystemInDarkTheme()
    return when (kind) {
        RoutingBadgeKind.ROUTING -> BadgeColors(
            container = MaterialTheme.colorScheme.surfaceContainerHigh,
            content = MaterialTheme.colorScheme.onSurfaceVariant,
        )

        RoutingBadgeKind.LOCAL -> if (dark) {
            BadgeColors(Color(0xFF124531), Color(0xFFA7F3D0))
        } else {
            BadgeColors(Color(0xFFD5F7E8), Color(0xFF065F46))
        }

        RoutingBadgeKind.CLOUD -> if (dark) {
            BadgeColors(Color(0xFF143A6B), Color(0xFFBFDBFE))
        } else {
            BadgeColors(Color(0xFFDBEAFE), Color(0xFF1E3A8A))
        }

        RoutingBadgeKind.CO_GEN_SPLIT -> if (dark) {
            BadgeColors(Color(0xFF1B3459), Color(0xFF5EEAD4))
        } else {
            BadgeColors(Color(0xFFE0ECFF), Color(0xFF0F5E57))
        }

        RoutingBadgeKind.CASCADED -> if (dark) {
            BadgeColors(Color(0xFF47257A), Color(0xFFE9D5FF))
        } else {
            BadgeColors(Color(0xFFF3E8FF), Color(0xFF581C87))
        }

        RoutingBadgeKind.USER_DEEPENED -> if (dark) {
            BadgeColors(Color(0xFF1C3B61), Color(0xFFBAE6FD))
        } else {
            BadgeColors(Color(0xFFE0F2FE), Color(0xFF0C4A6E))
        }

        RoutingBadgeKind.OFFLINE_LOCAL,
        RoutingBadgeKind.LOCAL_FALLBACK,
        -> if (dark) {
            BadgeColors(Color(0xFF543708), Color(0xFFFDE68A))
        } else {
            BadgeColors(Color(0xFFFEF3C7), Color(0xFF78350F))
        }

        RoutingBadgeKind.PRIVACY_LOCAL -> if (dark) {
            BadgeColors(Color(0xFF114B46), Color(0xFF99F6E4))
        } else {
            BadgeColors(Color(0xFFCCFBF1), Color(0xFF115E59))
        }

        RoutingBadgeKind.BLOCKED -> BadgeColors(
            container = MaterialTheme.colorScheme.errorContainer,
            content = MaterialTheme.colorScheme.onErrorContainer,
        )

        RoutingBadgeKind.OFFLINE_DRAFT,
        RoutingBadgeKind.LOCAL_UNVERIFIED,
        -> if (dark) {
            BadgeColors(Color(0xFF533900), Color(0xFFFFDFA0))
        } else {
            BadgeColors(Color(0xFFFFF1C9), Color(0xFF6A4500))
        }

        RoutingBadgeKind.RECONCILED_SLOTS -> if (dark) {
            BadgeColors(Color(0xFF0E4A39), Color(0xFFA7F3D0))
        } else {
            BadgeColors(Color(0xFFD1FAE5), Color(0xFF065F46))
        }

        RoutingBadgeKind.RECONCILED_PREMISE_FLIP -> if (dark) {
            BadgeColors(Color(0xFF5A1F46), Color(0xFFFFD6EC))
        } else {
            BadgeColors(Color(0xFFFCE7F3), Color(0xFF831843))
        }
    }
}

@Composable
fun HybridRouterTheme(
    darkTheme: Boolean = isSystemInDarkTheme(),
    dynamicColor: Boolean = true,
    content: @Composable () -> Unit,
) {
    val context = LocalContext.current
    val scheme = when {
        dynamicColor && Build.VERSION.SDK_INT >= Build.VERSION_CODES.S -> {
            if (darkTheme) dynamicDarkColorScheme(context) else dynamicLightColorScheme(context)
        }
        darkTheme -> DarkColors
        else -> LightColors
    }
    MaterialTheme(
        colorScheme = scheme,
        typography = HybridTypography,
        content = content,
    )
}
