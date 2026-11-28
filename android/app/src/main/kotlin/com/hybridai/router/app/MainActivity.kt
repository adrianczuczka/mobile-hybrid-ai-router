package com.hybridai.router.app

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.lifecycle.viewmodel.compose.viewModel
import com.hybridai.router.app.ui.HybridRouterScreen
import com.hybridai.router.app.ui.RouterViewModel
import com.hybridai.router.app.ui.theme.HybridRouterTheme

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        val app = application as HybridRouterApplication
        val factory = RouterViewModel.Factory(app.container)
        setContent {
            HybridRouterTheme {
                val vm: RouterViewModel = viewModel(factory = factory)
                HybridRouterScreen(viewModel = vm)
            }
        }
    }
}
